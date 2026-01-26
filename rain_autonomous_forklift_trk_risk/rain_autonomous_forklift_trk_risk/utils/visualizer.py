import math
import random
import numpy as np
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA

class Visualizer:
    """
    Rviz 시각화를 담당하는 클래스
    - 위험도 히트맵, 추적된 객체, 궤적, 센서 범위, BEV 그리드 등을 MarkerArray 형태로 발행
    """
    def __init__(self, node, cfg):
        self.node = node
        
        # 그리드 설정
        self.grid_size = cfg.grid.resolution # 그리드 해상도 (m)
        self.map_size_m = cfg.grid.map_size_m # 전체 맵 크기 (m)
        
        # 프레임 설정
        self.fixed_frame = cfg.point_cloud_map_pub_topic_frame

        # 토픽 설정
        self.topics = cfg

        # 그리드 계산 - 맵의 중심(center_x, center_y)을 기준으로 좌측 하단 좌표 계산
        self.origin_2d = np.array([cfg.grid.center_x - self.map_size_m/2,
                                   cfg.grid.center_y - self.map_size_m/2])
        # 그리드 가로/세로 셀 개수 계산
        self.width = int(self.map_size_m / self.grid_size)
        self.height = int(self.map_size_m / self.grid_size)

        self.color_map = {}
        self.color_visible = ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.15) # BEV 그리드용 색상 객체 미리 생성

        # 히트맵/그리드용 셀 중심 좌표 미리 계산
        x_coords = self.origin_2d[0] + (np.arange(self.width) + 0.5) * self.grid_size
        y_coords = self.origin_2d[1] + (np.arange(self.height) + 0.5) * self.grid_size
        cx, cy = np.meshgrid(x_coords, y_coords, indexing='xy')
        
        # (N, 3) 형태의 좌표 배열 생성
        self.heatmap_points_xyz = np.stack((cx.ravel(), cy.ravel(), np.full(self.width*self.height, -2.5)), axis=-1) # z = -2.5
        self.bev_grid_points_xyz = np.stack((cx.ravel(), cy.ravel(), np.full(self.width*self.height, -2.4)), axis=-1) # z = -2.4

        # Publishers 생성
        self.bev_pub = node.create_publisher(MarkerArray, self.topics.bev_grid_pub_topic, 10)
        self.tracked_obj_pub = node.create_publisher(MarkerArray, self.topics.tracked_objects_pub_topic, 10)
        self.trajectory_pub = node.create_publisher(MarkerArray, self.topics.trajectory_pub_topic, 10)
        self.heatmap_pub = node.create_publisher(MarkerArray, self.topics.heatmap_pub_topic, 10)
        self.sensor_range_pub = node.create_publisher(MarkerArray, self.topics.sensor_range_pub_topic, 10)
        self.frame_text_pub = node.create_publisher(MarkerArray, self.topics.frame_text_pub_topic, 10)
        self.eval_cell_pub = node.create_publisher(MarkerArray, self.topics.eval_cells_pub_topic, 10)

    def publish_tracked_markers(self, boxes, ids, stamp):
        """추적된 객체 Bbox 및 ID 텍스트 발행"""
        marker_array = MarkerArray()
        marker_array.markers.append(Marker(action=Marker.DELETEALL)) # 이전 마커 삭제

        for track_id, box in zip(ids, boxes):
            track_id = int(track_id)
            x, y, z, l, w, h, yaw = box

            # ID에 따른 색상 할당 (없으면 새로 생성)
            if track_id not in self.color_map:
                self.color_map[track_id] = ColorRGBA(r=random.random(), g=random.random(), b=random.random(), a=0.8)
            color = self.color_map[track_id]

            # BBox Marker (LINE_LIST 타입)
            bbox_marker = Marker(header=self._header(stamp), ns="tracked_bboxes", id=track_id, type=Marker.LINE_LIST, action=Marker.ADD)
            bbox_marker.scale.x = 0.1
            bbox_marker.color = color
            bbox_marker.lifetime.nanosec = 1000000000  # 1초 유지
            
            # Box 꼭짓점 계산 (z=0 평면)
            hl, hw = l/2, w/2
            corners = [[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]]
            c_yaw, s_yaw = math.cos(yaw), math.sin(yaw) # 회전 변환 (yaw 적용)
            
            pts = []
            for cx, cy in corners:
                # 회전 행렬 적용 + 평행 이동 (Global 좌표 변환)
                rx = cx * c_yaw - cy * s_yaw + x
                ry = cx * s_yaw + cy * c_yaw + y
                pts.append([rx, ry, 0.0])
            
            # LINE_LIST를 위한 점 연결 순서 (사각형 그리기: 0->1, 1->2, 2->3, 3->0)
            edges = [(0,1), (1,2), (2,3), (3,0)] # BBox 모서리 연결 정보
            for s, e in edges:
                bbox_marker.points.append(Point(x=pts[s][0], y=pts[s][1], z=pts[s][2]))
                bbox_marker.points.append(Point(x=pts[e][0], y=pts[e][1], z=pts[e][2]))
            marker_array.markers.append(bbox_marker)

            # Text Marker
            text_marker = Marker(header=self._header(stamp), ns="tracked_ids", id=track_id, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
            text_marker.pose.position = Point(x=float(x), y=float(y), z=0.5) # BBox 위쪽에 텍스트 위치
            text_marker.scale.z = 0.8 # 텍스트 크기
            text_marker.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0) # 흰색 텍스트
            text_marker.text = str(track_id)
            text_marker.lifetime.nanosec = 1000000000
            marker_array.markers.append(text_marker)

        self.tracked_obj_pub.publish(marker_array)

    def publish_final_heatmap(self, prob_grid, stamp):
        """최종 위험도 히트맵 발행"""
        marker = Marker(header=self._header(stamp), ns="risk_heatmap", id=0, type=Marker.CUBE_LIST, action=Marker.ADD)
        marker.pose.orientation.w = 1.0
        marker.scale.x = self.grid_size
        marker.scale.y = self.grid_size
        marker.scale.z = 0.05
        
        marker.points = [Point(x=p[0], y=p[1], z=p[2]) for p in self.heatmap_points_xyz]
        prob_flat = prob_grid.ravel() # 1D 배열로 변환
        marker.colors = [self._get_color_from_probability(p) for p in prob_flat] # 색상 할당
        
        self.heatmap_pub.publish(MarkerArray(markers=[marker]))

    def publish_bev_grid(self, bev_grid, sensor_range_mask, stamp):
        """BEV 그리드(센싱 가능 영역) 발행 (센서 범위 내만 표시)"""
        marker = Marker(header=self._header(stamp), ns="bev_grid", id=0, type=Marker.CUBE_LIST, action=Marker.ADD)
        marker.pose.position.z = 0.5
        marker.pose.orientation.w = 1.0
        marker.lifetime.nanosec = 1000000000
        
        marker.scale.x = self.grid_size
        marker.scale.y = self.grid_size
        marker.scale.z = 0.05
        
        # 마스킹: VISIBLE(0) 이고 동시에 센서 범위 내인 셀
        flat_grid = bev_grid.ravel()
        flat_range_mask = sensor_range_mask.ravel()
        
        VISIBLE = 0 
        final_mask = (flat_grid == VISIBLE) & flat_range_mask # 센싱 가능한 영역이면서 최대 센싱 범위 내
        visible_indices = np.where(final_mask)[0] # 조건을 만족하는 셀의 인덱스만 추출
        
        # 센싱 가능한 셀이 있는 경우에만 발행
        if visible_indices.size > 0:
            visible_points = self.bev_grid_points_xyz[visible_indices]
            marker.points = [Point(x=p[0], y=p[1], z=p[2]) for p in visible_points]
            marker.colors = [self.color_visible] * len(marker.points)
            self.bev_pub.publish(MarkerArray(markers=[marker]))
        else:
            marker.action = Marker.DELETE # 발행할 셀이 없으면 마커 삭제
            self.bev_pub.publish(MarkerArray(markers=[marker]))

    def publish_trajectories(self, tracker, stamp):
        """객체 궤적 발행"""
        marker_array = MarkerArray()
        
        for track_id, trajectory_obj in tracker.active_trajectories.items():
            tid = int(track_id)
            if tid not in self.color_map: continue

            line_marker = Marker(header=self._header(stamp), ns="trajectories", id=tid, type=Marker.LINE_STRIP, action=Marker.ADD)
            line_marker.scale.x = 0.05 # 선 두께
            line_marker.color = self.color_map[tid] # ID에 따른 색상 사용
            line_marker.pose.orientation.w = 1.0
            
            # 궤적의 모든 점(point)을 순서대로 마커에 추가
            sorted_timestamps = sorted(trajectory_obj.trajectory.keys())
            for timestamp in sorted_timestamps:
                obj_state = trajectory_obj.trajectory[timestamp]
                
                # 업데이트된 상태(실측 기반)를 우선하고, 없으면 예측 상태 사용
                current_state = obj_state.updated_state if obj_state.updated_state is not None else obj_state.predicted_state
                
                if current_state is not None:
                    pos = current_state[0:3].flatten() # x,y,z 위치 추출
                    line_marker.points.append(Point(x=float(pos[0]), y=float(pos[1]), z=float(pos[2])))
            
            if len(line_marker.points) >= 2:
                marker_array.markers.append(line_marker)
                
        if marker_array.markers:
            self.trajectory_pub.publish(marker_array)

    def publish_sensor_range(self, sensor_pos, r_max, stamp):
        """센서 범위 원통(Cylinder) 형태로 발행"""
        marker = Marker(header=self._header(stamp), ns="sensor_range", id=0, type=Marker.CYLINDER, action=Marker.ADD)
        marker.pose.position = Point(x=float(sensor_pos[0]), y=float(sensor_pos[1]), z=-2.5)
        marker.pose.orientation.w = 1.0
        marker.scale.x = r_max * 2.0
        marker.scale.y = r_max * 2.0
        marker.scale.z = 0.05
        marker.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.10) # 매우 투명한 흰색
        marker.lifetime.nanosec = 1500000000 # 1.5초
        
        self.sensor_range_pub.publish(MarkerArray(markers=[marker]))

    def publish_frame_text(self, frame_count, stamp):
        """Frame 카운트 텍스트 발행"""
        text_marker = Marker(header=self._header(stamp), ns="frame_count", id=0, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
        # 텍스트 위치는 맵 좌측 상단 근처로 설정
        text_marker.pose.position.x = self.origin_2d[0] + 15.0
        text_marker.pose.position.y = self.origin_2d[1] + self.height * self.grid_size - 35.0
        text_marker.pose.position.z = 0.0
        text_marker.scale.z = 1.5 # 폰트 크기
        text_marker.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        text_marker.text = f"Frame: {frame_count}" # 텍스트 내용
        text_marker.lifetime.nanosec = 1000000000
        
        self.frame_text_pub.publish(MarkerArray(markers=[text_marker]))

    def publish_evaluation_cells(self, cell_coords_dict, stamp):
        """평가 대상 셀 경계 및 라벨 발행"""
        marker_array = MarkerArray()
        z_level = -2.3
        
        for i, (name, (row, col)) in enumerate(cell_coords_dict.items()):
            x_min = self.origin_2d[0] + col * self.grid_size # 셀의 최소 x 좌표
            y_min = self.origin_2d[1] + row * self.grid_size # 셀의 최소 y 좌표
            x_max = x_min + self.grid_size # 셀의 최대 x 좌표
            y_max = y_min + self.grid_size # 셀의 최대 y 좌표

            # 경계선 마커 (LINE_LIST)
            line_marker = Marker(header=self._header(stamp), ns="eval_cell_borders", id=i*2, type=Marker.LINE_LIST, action=Marker.ADD)
            line_marker.scale.x = 0.05
            line_marker.color = ColorRGBA(r=0.0, g=1.0, b=1.0, a=1.0)
            line_marker.lifetime.nanosec = 1000000000
            
            # 경계선 꼭짓점 정의
            pts = [
                Point(x=x_min, y=y_min, z=z_level), Point(x=x_max, y=y_min, z=z_level),
                Point(x=x_max, y=y_min, z=z_level), Point(x=x_max, y=y_max, z=z_level),
                Point(x=x_max, y=y_max, z=z_level), Point(x=x_min, y=y_max, z=z_level),
                Point(x=x_min, y=y_max, z=z_level), Point(x=x_min, y=y_min, z=z_level)
            ]
            line_marker.points = pts
            marker_array.markers.append(line_marker)

            # Label (TEXT)
            text_marker = Marker(header=self._header(stamp), ns="eval_cell_labels", id=i*2+1, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
            text_marker.pose.position = Point(x=x_min + self.grid_size/2, y=y_min + self.grid_size*2, z=z_level+0.5)
            text_marker.scale.z = 0.5
            text_marker.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            text_marker.text = f"Cell_{name}"
            text_marker.lifetime.nanosec = 1000000000
            marker_array.markers.append(text_marker)
            
        self.eval_cell_pub.publish(marker_array)

    def _get_color_from_probability(self, p):
        """
        위험도 확률(p)을 받아 RGBA 색상으로 변환
        - p < 0.5: 파란색 계열 (안전)
        - p >= 0.5: 빨간색 계열 (위험)
        - 확률에 따라 투명도(Alpha)를 조절하여 그라데이션 효과 구현
        """
        c = ColorRGBA(a=0.0)
        p = np.clip(p, 0.001, 0.999)
        
        # 투명도 설정
        MIN_ALPHA = 0.01
        MAX_ALPHA = 0.99
        ALPHA_RANGE = MAX_ALPHA - MIN_ALPHA
        
        # 파란색 그라데이션
        if p < 0.5:
            # 안전 (Blue): 확률이 낮을수록 더 불투명(선명)하게, 0.5에 가까울수록 투명하게
            c.b = 1.0
            c.a = MIN_ALPHA + ((1.0 - p*2.0) * ALPHA_RANGE)
        else: # 빨간색 그라데이션
            # 위험 (Red): 확률이 높을수록 더 불투명(선명)하게, 0.5에 가까울수록 투명하게
            c.r = 1.0
            c.a = MIN_ALPHA + ((p - 0.5)*2.0 * ALPHA_RANGE)
        return c

    def _header(self, stamp):
        marker = Marker()
        marker.header.frame_id = self.fixed_frame
        marker.header.stamp = stamp
        return marker.header