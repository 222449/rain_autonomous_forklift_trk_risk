import rclpy
from rclpy.node import Node
from rclpy.time import Time
from message_filters import Subscriber, ApproximateTimeSynchronizer
from sensor_msgs.msg import PointCloud2, PointField
from geometry_msgs.msg import PoseStamped, TransformStamped
from visualization_msgs.msg import MarkerArray
from tf2_ros import TransformBroadcaster
import numpy as np
import os
import threading
from collections import deque
from easydict import EasyDict
import yaml
from ament_index_python.packages import get_package_share_directory

from .tracking_spatial_risk.bev_analyzer import GridAnalyzer
from .tracking_spatial_risk.risk_updater import RiskGridUpdater
from .tracking_spatial_risk.tracker import Tracker3D
from .tracking_spatial_risk.evaluation import EvaluationTracker

from .utils.utils import pose_to_matrix, marker_array_to_boxes
from .utils.visualizer import Visualizer

class RiskEstimationNode(Node):
    def __init__(self):
        super().__init__('rain_autonomous_forklift_trk_risk')
        self.get_logger().info("Spatial Risk Analysis Node Initializing...")

        # 1. 파라미터 선언 및 설정
        self.declare_parameters(
            namespace='',
            parameters=[
                # Subscriber Topics
                ('current_pose_sub_topic', '/rain/autonomous_forklift/current_pose'),
                ('point_cloud_map_sub_topic', '/rain/autonomous_forklift/map_pc'),
                ('object_marker_sub_topic', '/rain/autonomous_forklift/obj_marker'),
                
                # Publisher Topics
                ('current_pose_pub_topic', '/rain/autonomous_forklift/current_posed'),
                ('point_cloud_map_pub_topic', '/rain/autonomous_forklift/map_pcd'),
                ('bev_grid_pub_topic', '/rain/autonomous_forklift/bev_grid'),
                ('tracked_objects_pub_topic', '/rain/autonomous_forklift/tracked_objects'),
                ('trajectory_pub_topic', '/rain/autonomous_forklift/trajectory'),
                ('heatmap_pub_topic', '/rain/autonomous_forklift/risk_heatmap'),
                ('sensor_range_pub_topic', '/rain/autonomous_forklift/sensor_range'),
                ('frame_text_pub_topic', '/rain/autonomous_forklift/frame_text'),
                ('eval_cells_pub_topic', '/rain/autonomous_forklift/eval_cells'),
                
                # Frame
                ('point_cloud_map_pub_topic_frame', 'map'),

                # Algorithm Params
                ('grid.resolution', 0.4),
                ('grid.map_size_m', 40.0),
                ('grid.center_x', 0.0),
                ('grid.center_y', 0.0),
                ('risk.chi2_threshold', 5.99),
                ('risk.r_max', 20.0),
                ('risk.covariance_inflation_factor', 30.0),
                ('tracker.box_type', 'OpenPCDet'),
                ('tracker.tracking_features', False),
                ('tracker.bb_as_features', False),
                ('kalman_filter.state_func_covariance', 100.0),
                ('kalman_filter.measure_func_covariance', 0.1),
                ('kalman_filter.prediction_score_decay', 0.03),
                ('kalman_filter.lidar_scanning_frequency', 10.0),
                ('thresholds.max_prediction_num', 5),
                ('thresholds.max_prediction_num_for_new_object', 3),
                ('thresholds.input_score', 0.5),
                ('thresholds.init_score', 0.8),
                ('thresholds.update_score', 0.5),
                ('thresholds.post_score', 0.5),
            ]
        )
        
        # YAML 설정 파일 로드
        config_path = os.path.join(
            get_package_share_directory('rain_autonomous_forklift_trk_risk'),
            'config', 'rain_autonomous_forklift_trk_risk_param.yaml'
        )
        with open(config_path, 'r') as f:
            yaml_params = yaml.safe_load(f)
            target_namespace = '/object_tracker_spatial_risk'
    
            if target_namespace in yaml_params:
                yaml_params = yaml_params[target_namespace]['ros__parameters']
            elif '/**' in yaml_params:
                yaml_params = yaml_params['/**']['ros__parameters']
            
        self.cfg = EasyDict(yaml_params)

        # --- 2. 모듈 초기화 ---
        grid_res = self.cfg.grid.resolution
        map_size = self.cfg.grid.map_size_m
        cx, cy = self.cfg.grid.center_x, self.cfg.grid.center_y
        
        # 그리드 원점 및 크기 계산
        self.origin_2d = np.array([cx - map_size/2, cy - map_size/2])
        self.width = int(map_size / grid_res)
        self.height = int(map_size / grid_res)

        # 각 기능별 클래스 인스턴스 생성
        self.analyzer = GridAnalyzer(grid_res, self.origin_2d, self.width, self.height)
        self.updater = RiskGridUpdater(
            grid_res, self.origin_2d, self.width, self.height,
            chi2_threshold=self.cfg.risk.chi2_threshold,
            R_max=self.cfg.risk.r_max
        )
        self.tracker = Tracker3D(config=self.cfg)
        
        # 평가를 위한 특정 셀 좌표 정의 (실험 환경에 맞춰 수정 필요)
        self.eval_tracker = EvaluationTracker(
            cell_coords_dict={'A':(42,25), 'B':(52,50), 'C':(65,25)}, 
            grid_shape=(self.height, self.width)
        )
        self.viz = Visualizer(self, self.cfg) # 시각화 도구

        # --- 3. ROS 인터페이스 설정 ---
        self.tf_broadcaster = TransformBroadcaster(self) # TF 발행기
        
        # Publishers
        self.pcd_pub = self.create_publisher(PointCloud2, self.cfg.point_cloud_map_pub_topic, 10)
        self.pose_pub = self.create_publisher(PoseStamped, self.cfg.current_pose_pub_topic, 10)
        
        # LiDAR(map_pc)와 Position(current_pose)은 시간 동기화
        # message_filters를 사용하여 두 토픽의 타임스탬프가 일치할 때만 콜백 실행
        self.pcd_sub = Subscriber(self, PointCloud2, self.cfg.point_cloud_map_sub_topic)
        self.pose_sub = Subscriber(self, PoseStamped, self.cfg.current_pose_sub_topic)
        
        self.sync = ApproximateTimeSynchronizer(
            [self.pcd_sub, self.pose_sub], 
            queue_size=50, 
            slop=0.5  # 0.5초 이내 오차 허용 (동기화)
        )
        self.sync.registerCallback(self.sync_callback)

        # obj_marker는 별도 수신
        self.obj_sub = self.create_subscription(
            MarkerArray, 
            self.cfg.object_marker_sub_topic,
            self.obj_callback, 
            10
        )

        # 객체 데이터를 임시 저장할 큐 (최신 50개 유지)
        self.obj_queue = deque(maxlen=50)
        self.lock = threading.Lock() # 쓰레드 안전성을 위한 락
        self.frame_count = 0

    def obj_callback(self, msg):
        """객체 마커 수신 시 큐에 저장"""
        with self.lock:
            self.obj_queue.append(msg)

    def get_nearest_obj_msg(self, target_time_nanosec):
        """타겟 시간(LiDAR Timestamp)과 가장 가까운 객체 메시지 검색"""
        best_msg = None
        min_diff = float('inf')
        
        with self.lock:
            if not self.obj_queue:
                return None
            
            for msg in self.obj_queue:
                # 메시지 타입에 따라 타임스탬프 추출 방식 분기 처리
                if hasattr(msg, 'header'):
                    msg_time = Time.from_msg(msg.header.stamp).nanoseconds
                elif msg.markers and hasattr(msg.markers[0].header, 'stamp'):
                     msg_time = Time.from_msg(msg.markers[0].header.stamp).nanoseconds
                else:
                    # 타임스탬프 없으면 건너뜀
                    continue

                # 시간 차이 계산
                diff = abs(msg_time - target_time_nanosec)
                
                # 가장 차이가 적은 메시지 선택
                if diff < min_diff:
                    min_diff = diff
                    best_msg = msg

        return best_msg

    def sync_callback(self, pcd_msg, pose_msg):
        """
        동기화된 Pcd, Pose를 받고, 시간대가 맞는 Obj를 찾아 전체 파이프라인 실행
        """
        # 1. 데이터 매칭 (LiDAR 시간 기준 가장 가까운 객체 데이터 찾기)
        current_time = Time.from_msg(pcd_msg.header.stamp)
        target_nanosec = current_time.nanoseconds
        
        obj_msg = self.get_nearest_obj_msg(target_nanosec)
        if obj_msg is None:
            obj_msg = MarkerArray() # 데이터 없으면 빈 배열
        
        stamp = pcd_msg.header.stamp # 모든 발행 메시지에 사용할 기준 타임스탬프
        
        # 2. Publish TF & Pose
        self.publish_tf(pose_msg)
        
        # 3. 데이터 전처리
        pose_matrix = pose_to_matrix(pose_msg.pose)
        sensor_pos = np.array([pose_msg.pose.position.x, pose_msg.pose.position.y, pose_msg.pose.position.z])
        
        # Sensor Range (R_max)
        self.viz.publish_sensor_range(sensor_pos, self.cfg.risk.r_max, stamp)
        
        # 4. 객체 추적 (Tracking) 수행
        local_boxes = marker_array_to_boxes(obj_msg) # 마커를 BBox 배열로 변환
        scores = np.ones(len(local_boxes)) if len(local_boxes) > 0 else np.array([])
        
        tracked_boxes, tracked_ids = self.tracker.tracking(
            bbs_3D=local_boxes, scores=scores, pose=pose_matrix, timestamp=self.frame_count
        )
        
        # 추적 결과 시각화
        if len(tracked_boxes) > 0:
            self.viz.publish_tracked_markers(tracked_boxes, tracked_ids, stamp) # 추적 마커 발행
            
        self.viz.publish_trajectories(self.tracker, stamp) # 궤적 발행
        
        # 5. 포인트 클라우드 처리 및 위험도 분석
        points_struct = self.pointcloud2_to_numpy(pcd_msg)
        if points_struct is not None:
            # 5-1. 필터링 및 BEV 포인트 클라우드 생성
            indices = self.filter_points(points_struct)
            filtered = np.delete(points_struct, indices)
            filtered_xyz_map = np.vstack((filtered['x'], filtered['y'], filtered['z'])).T
            
            # 필터링된 포인트를 z=0 바닥면으로 투영하여 /map_pcd로 발행
            bev_pts = filtered_xyz_map.copy()
            bev_pts[:, 2] = 0.0 # z=0 으로 투영
            self.publish_pcd(bev_pts, stamp)
            
            # 5-2. 사각지대(Occlusion) 분석 - Ray Casting을 통해 센서에서 보이지 않는 영역 판별
            bev_grid = self.analyzer.analyze(filtered_xyz_map, sensor_pos)
            
            # BEV 그리드 시각화 (센서 범위 내에서만)
            sensor_range_mask = self.updater.get_sensor_range_mask(sensor_pos[:2]) # 센서 범위 마스크
            self.viz.publish_bev_grid(bev_grid, sensor_range_mask, stamp) # BEV 그리드 발행
            
            # 5-3. 위험도 업데이트
            prob_grid, c1_mask, c2_mask, c3_mask = self.updater.update(
                bev_grid, self.tracker, sensor_pos, 
                self.cfg.risk.covariance_inflation_factor
            )
            
            # 5-4. 평가 및 최종 시각화
            self.eval_tracker.update(self.frame_count, prob_grid, c1_mask, c2_mask, c3_mask)
            
            self.viz.publish_final_heatmap(prob_grid, stamp) # 최종 위험도 그리드 히트맵 발행
            self.viz.publish_frame_text(self.frame_count, stamp) # 프레임 번호 텍스트 발행
            self.viz.publish_evaluation_cells(self.eval_tracker.cell_coords, stamp) # 평가할 셀 위치 표시

        self.frame_count += 1

    def publish_tf(self, pose_msg):
        """지게차의 위치 정보를 TF(Transform)로 브로드캐스팅"""
        t = TransformStamped()
        t.header = pose_msg.header
        t.child_frame_id = "sensor(forklift)"
        
        t.transform.translation.x = pose_msg.pose.position.x
        t.transform.translation.y = pose_msg.pose.position.y
        t.transform.translation.z = pose_msg.pose.position.z
        t.transform.rotation = pose_msg.pose.orientation
        
        self.tf_broadcaster.sendTransform(t)
        self.pose_pub.publish(pose_msg)

    def pointcloud2_to_numpy(self, msg):
        """PointCloud2 메시지를 파싱하여 NumPy 구조체 배열로 변환"""
        # 'x', 'y', 'z' 필드만 추출하기 위한 dtype 정의
        dtype = [('x', '<f4'), ('y', '<f4'), ('z', '<f4')]
        try:
            data = np.frombuffer(msg.data, dtype=np.uint8).reshape(-1, msg.point_step)
            return data[:, :12].view(dtype=dtype).reshape(-1) # 앞의 12바이트(x,y,z)만 잘라내어 구조체 배열로 변환
        except Exception:
            return None

    def filter_points(self, points):
        """
        필터링
        - 높이(z) 기준 필터링
        - 센서 주변(반경 1.4m 이내) 필터링
        """
        z = points['z']
        x = points['x']
        y = points['y']
        # ROI & z Range Filtering
        mask = (z <= -1.3) | (z >= 4.0) | ((z >= -0.65) & (z <= 0.58)) | ((x**2 + y**2 + z**2) < 1.96)
        return np.where(mask)[0]

    def publish_pcd(self, points, stamp):
        """NumPy 배열을 PointCloud2 메시지로 변환하여 발행"""
        pcd_msg = PointCloud2()
        pcd_msg.header.stamp = stamp
        pcd_msg.header.frame_id = self.cfg.point_cloud_map_pub_topic_frame
        pcd_msg.height = 1
        pcd_msg.width = len(points) # 포인트 수
        pcd_msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1)
        ]
        pcd_msg.point_step = 12
        pcd_msg.row_step = 12 * len(points) 
        pcd_msg.data = points.astype(np.float32).tobytes()
        self.pcd_pub.publish(pcd_msg)

def main(args=None):
    rclpy.init(args=args)
    node = RiskEstimationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('사용자에 의해 노드가 종료되었습니다.')
    finally:
        try:
            # 노드 종료 시 평가 그래프 저장
            node.eval_tracker.save_plot(output_dir=".")
        except Exception as e:
            node.get_logger().error(f"Evaluation 파일 저장 실패: {e}")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()