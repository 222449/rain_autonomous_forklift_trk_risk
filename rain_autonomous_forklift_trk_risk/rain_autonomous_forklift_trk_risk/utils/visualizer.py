import math
import random
import numpy as np
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA

class Visualizer:
    def __init__(self, node, grid_params):
        self.node = node
        self.grid_size = grid_params.resolution
        self.map_size_m = grid_params.map_size_m
        
        # 그리드 원점 및 크기 계산
        self.origin_2d = np.array([grid_params.center_x - self.map_size_m/2,
                                   grid_params.center_y - self.map_size_m/2])
        self.width = int(self.map_size_m / self.grid_size)
        self.height = int(self.map_size_m / self.grid_size)

        self.color_map = {}
        self.color_visible = ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.15)

        # 히트맵/그리드용 포인트 좌표 미리 계산
        x_coords = self.origin_2d[0] + (np.arange(self.width) + 0.5) * self.grid_size
        y_coords = self.origin_2d[1] + (np.arange(self.height) + 0.5) * self.grid_size
        cx, cy = np.meshgrid(x_coords, y_coords, indexing='xy')
        
        # (N, 3) 형태의 좌표 배열 캐싱
        self.heatmap_points_xyz = np.stack((cx.ravel(), cy.ravel(), np.full(self.width*self.height, -2.5)), axis=-1)
        self.bev_grid_points_xyz = np.stack((cx.ravel(), cy.ravel(), np.full(self.width*self.height, -2.4)), axis=-1)

        # Publishers 생성
        self.pub_bev = node.create_publisher(MarkerArray, '/bev_grid', 10)
        self.pub_obj = node.create_publisher(MarkerArray, '/tracked_objects', 10)
        self.pub_traj = node.create_publisher(MarkerArray, '/trajectory', 10)
        self.pub_heatmap = node.create_publisher(MarkerArray, '/final_risk_heatmap', 10)
        self.pub_cov = node.create_publisher(MarkerArray, '/covariance_ellipse', 10)
        self.pub_range = node.create_publisher(MarkerArray, '/sensor_range', 10)
        self.pub_text = node.create_publisher(MarkerArray, '/frame_text', 10)
        self.pub_eval = node.create_publisher(MarkerArray, '/eval_cells', 10)

    def publish_tracked_markers(self, boxes, ids, stamp):
        """추적된 객체 Bbox 및 ID 텍스트 발행"""
        marker_array = MarkerArray()
        marker_array.markers.append(Marker(action=Marker.DELETEALL))

        for track_id, box in zip(ids, boxes):
            track_id = int(track_id)
            x, y, z, l, w, h, yaw = box

            if track_id not in self.color_map:
                self.color_map[track_id] = ColorRGBA(r=random.random(), g=random.random(), b=random.random(), a=0.8)
            color = self.color_map[track_id]

            # BBox Marker (LINE_LIST)
            m = Marker(header=self._header(stamp), ns="tracked_bboxes", id=track_id, type=Marker.LINE_LIST, action=Marker.ADD)
            m.scale.x = 0.1
            m.color = color
            m.lifetime.nanosec = 1000000000  # 1초
            
            # Box Corners 계산 (z=0 평면)
            hl, hw = l/2, w/2
            corners = [[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]]
            c_yaw, s_yaw = math.cos(yaw), math.sin(yaw)
            
            pts = []
            for cx, cy in corners:
                rx = cx * c_yaw - cy * s_yaw + x
                ry = cx * s_yaw + cy * c_yaw + y
                pts.append([rx, ry, 0.0])
            
            edges = [(0,1), (1,2), (2,3), (3,0)]
            for s, e in edges:
                m.points.append(Point(x=pts[s][0], y=pts[s][1], z=pts[s][2]))
                m.points.append(Point(x=pts[e][0], y=pts[e][1], z=pts[e][2]))
            marker_array.markers.append(m)

            # Text Marker
            tm = Marker(header=self._header(stamp), ns="tracked_ids", id=track_id, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
            tm.pose.position = Point(x=float(x), y=float(y), z=0.5)
            tm.scale.z = 0.8
            tm.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            tm.text = str(track_id)
            tm.lifetime.nanosec = 1000000000
            marker_array.markers.append(tm)

        self.pub_obj.publish(marker_array)

    def publish_final_heatmap(self, prob_grid, stamp):
        """최종 위험도 히트맵 발행"""
        marker = Marker(header=self._header(stamp), ns="final_risk_heatmap", id=0, type=Marker.CUBE_LIST, action=Marker.ADD)
        marker.pose.orientation.w = 1.0
        marker.scale.x = self.grid_size
        marker.scale.y = self.grid_size
        marker.scale.z = 0.05
        
        marker.points = [Point(x=p[0], y=p[1], z=p[2]) for p in self.heatmap_points_xyz]
        prob_flat = prob_grid.ravel()
        marker.colors = [self._get_color_from_prob(p) for p in prob_flat]
        
        self.pub_heatmap.publish(MarkerArray(markers=[marker]))

    def publish_covariance_ellipses(self, tracker, tracked_ids, stamp, chi2_thresh):
        """공분산 타원 발행"""
        marker_array = MarkerArray()
        marker_array.markers.append(Marker(action=Marker.DELETEALL))
        
        scale_factor = math.sqrt(chi2_thresh)
        
        for track_id in tracked_ids:
            tid = int(track_id)
            if tid not in tracker.active_trajectories: continue
            
            traj = tracker.active_trajectories[tid]
            last_ts = max(traj.trajectory.keys())
            obj = traj.trajectory[last_ts]
            
            state = obj.updated_state if obj.updated_state is not None else obj.predicted_state
            cov = obj.updated_covariance if obj.updated_covariance is not None else obj.predicted_covariance
            
            if state is None or cov is None: continue
            
            pos = state[0:2].flatten()
            cov2d = cov[0:2, 0:2]
            
            try:
                vals, vecs = np.linalg.eig(cov2d)
            except np.linalg.LinAlgError:
                continue
            
            m = Marker(header=self._header(stamp), ns="covariance_ellipse", id=tid, type=Marker.CYLINDER, action=Marker.ADD)
            m.pose.position = Point(x=float(pos[0]), y=float(pos[1]), z=float(state[2].flatten()[0]) - 2.3)
            
            yaw = math.atan2(vecs[1, 0], vecs[0, 0])
            m.pose.orientation.z = math.sin(yaw/2)
            m.pose.orientation.w = math.cos(yaw/2)
            
            m.scale.x = math.sqrt(max(vals[0].real, 0)) * scale_factor * 2.0
            m.scale.y = math.sqrt(max(vals[1].real, 0)) * scale_factor * 2.0
            m.scale.z = 0.05
            m.lifetime.nanosec = 1000000000
            
            if tid in self.color_map:
                c = self.color_map[tid]
                m.color = ColorRGBA(r=c.r, g=c.g, b=c.b, a=0.8)
            else:
                m.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.8)
                
            marker_array.markers.append(m)
        self.pub_cov.publish(marker_array)

    def publish_bev_grid(self, bev_grid, sensor_range_mask, stamp):
        """BEV 그리드(센싱 가능 영역) 발행"""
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
        
        # GridAnalyzer.VISIBLE 값은 0이라고 가정 (상수를 직접 참조하거나 인자로 받아도 됨)
        VISIBLE = 0 
        final_mask = (flat_grid == VISIBLE) & flat_range_mask
        visible_indices = np.where(final_mask)[0]
        
        if visible_indices.size > 0:
            visible_points = self.bev_grid_points_xyz[visible_indices]
            marker.points = [Point(x=p[0], y=p[1], z=p[2]) for p in visible_points]
            marker.colors = [self.color_visible] * len(marker.points)
            self.pub_bev.publish(MarkerArray(markers=[marker]))

    def publish_trajectories(self, tracker, stamp):
        """객체 궤적 발행"""
        marker_array = MarkerArray()
        
        for track_id, trajectory_obj in tracker.active_trajectories.items():
            tid = int(track_id)
            if tid not in self.color_map: continue

            m = Marker(header=self._header(stamp), ns="trajectories", id=tid, type=Marker.LINE_STRIP, action=Marker.ADD)
            m.scale.x = 0.05
            m.color = self.color_map[tid]
            m.pose.orientation.w = 1.0
            
            sorted_timestamps = sorted(trajectory_obj.trajectory.keys())
            for ts in sorted_timestamps:
                obj_state = trajectory_obj.trajectory[ts]
                state = obj_state.updated_state if obj_state.updated_state is not None else obj_state.predicted_state
                
                if state is not None:
                    pos = state[0:3].flatten()
                    m.points.append(Point(x=float(pos[0]), y=float(pos[1]), z=float(pos[2])))
            
            if len(m.points) >= 2:
                marker_array.markers.append(m)
                
        if marker_array.markers:
            self.pub_traj.publish(marker_array)

    def publish_sensor_range(self, sensor_pos, r_max, stamp):
        """센서 범위 원(Cylinder) 발행"""
        m = Marker(header=self._header(stamp), ns="sensor_range", id=0, type=Marker.CYLINDER, action=Marker.ADD)
        m.pose.position = Point(x=float(sensor_pos[0]), y=float(sensor_pos[1]), z=-2.5)
        m.pose.orientation.w = 1.0
        m.scale.x = r_max * 2.0
        m.scale.y = r_max * 2.0
        m.scale.z = 0.05
        m.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.10)
        m.lifetime.nanosec = 1500000000 # 1.5초
        
        self.pub_range.publish(MarkerArray(markers=[m]))

    def publish_frame_text(self, frame_count, stamp):
        """Frame 카운트 텍스트 발행"""
        m = Marker(header=self._header(stamp), ns="frame_count", id=0, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
        # 텍스트 위치는 맵 좌측 상단 근처로 설정
        m.pose.position.x = self.origin_2d[0] + 15.0
        m.pose.position.y = self.origin_2d[1] + self.height * self.grid_size - 35.0
        m.pose.position.z = 0.0
        m.scale.z = 1.5
        m.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        m.text = f"Frame: {frame_count}"
        m.lifetime.nanosec = 1000000000
        
        self.pub_text.publish(MarkerArray(markers=[m]))

    def publish_evaluation_cells(self, cell_coords_dict, stamp):
        """평가 대상 셀 경계 및 라벨 발행"""
        marker_array = MarkerArray()
        z_level = -2.3
        
        for i, (name, (row, col)) in enumerate(cell_coords_dict.items()):
            x_min = self.origin_2d[0] + col * self.grid_size
            y_min = self.origin_2d[1] + row * self.grid_size
            x_max = x_min + self.grid_size
            y_max = y_min + self.grid_size

            # Border (LINE_LIST)
            lm = Marker(header=self._header(stamp), ns="eval_cell_borders", id=i*2, type=Marker.LINE_LIST, action=Marker.ADD)
            lm.scale.x = 0.05
            lm.color = ColorRGBA(r=0.0, g=1.0, b=1.0, a=1.0)
            lm.lifetime.nanosec = 1000000000
            
            pts = [
                Point(x=x_min, y=y_min, z=z_level), Point(x=x_max, y=y_min, z=z_level),
                Point(x=x_max, y=y_min, z=z_level), Point(x=x_max, y=y_max, z=z_level),
                Point(x=x_max, y=y_max, z=z_level), Point(x=x_min, y=y_max, z=z_level),
                Point(x=x_min, y=y_max, z=z_level), Point(x=x_min, y=y_min, z=z_level)
            ]
            lm.points = pts
            marker_array.markers.append(lm)

            # Label (TEXT)
            tm = Marker(header=self._header(stamp), ns="eval_cell_labels", id=i*2+1, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
            tm.pose.position = Point(x=x_min + self.grid_size/2, y=y_min + self.grid_size*2, z=z_level+0.5)
            tm.scale.z = 0.5
            tm.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            tm.text = f"Cell_{name}"
            tm.lifetime.nanosec = 1000000000
            marker_array.markers.append(tm)
            
        self.pub_eval.publish(marker_array)

    def _get_color_from_prob(self, p):
        c = ColorRGBA(a=0.0)
        p = np.clip(p, 0.001, 0.999)
        if p < 0.5:
            c.b = 1.0
            c.a = 0.01 + ((1.0 - p*2.0) * 0.98)
        else:
            c.r = 1.0
            c.a = 0.01 + ((p - 0.5)*2.0 * 0.98)
        return c

    def _header(self, stamp):
        m = Marker()
        m.header.frame_id = "map"
        m.header.stamp = stamp
        return m.header