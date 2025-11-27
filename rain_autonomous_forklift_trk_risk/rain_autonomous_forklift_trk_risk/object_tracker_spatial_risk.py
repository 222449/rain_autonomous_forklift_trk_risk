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

        # 1. Parameter Declaration (Flat Style)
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
                ('latency', -1.0),
            ]
        )
        
        # Load YAML Config for Tracker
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

        # --- 2. Setup Grid & Modules ---
        grid_res = self.cfg.grid.resolution
        map_size = self.cfg.grid.map_size_m
        cx, cy = self.cfg.grid.center_x, self.cfg.grid.center_y
        
        self.origin_2d = np.array([cx - map_size/2, cy - map_size/2])
        self.width = int(map_size / grid_res)
        self.height = int(map_size / grid_res)

        self.analyzer = GridAnalyzer(grid_res, self.origin_2d, self.width, self.height)
        self.updater = RiskGridUpdater(
            grid_res, self.origin_2d, self.width, self.height,
            chi2_threshold=self.cfg.risk.chi2_threshold,
            R_max=self.cfg.risk.r_max
        )
        self.tracker = Tracker3D(config=self.cfg)
        self.eval_tracker = EvaluationTracker(
            cell_coords_dict={'A':(42,25), 'B':(52,50), 'C':(65,25)}, 
            grid_shape=(self.height, self.width)
        )
        self.viz = Visualizer(self, self.cfg)

        # --- 3. ROS Interfaces ---
        self.tf_broadcaster = TransformBroadcaster(self)
        self.pcd_pub = self.create_publisher(PointCloud2, self.cfg.point_cloud_map_pub_topic, 10)
        self.pose_pub = self.create_publisher(PoseStamped, self.cfg.current_pose_pub_topic, 10)
        
        # [Sync Group] map_pc(LiDAR) + current_pose(Position) : Strict Sync
        # message_filters.Subscriber 사용
        self.pcd_sub = Subscriber(self, PointCloud2, self.cfg.point_cloud_map_sub_topic)
        self.pose_sub = Subscriber(self, PoseStamped, self.cfg.current_pose_sub_topic)
        
        self.sync = ApproximateTimeSynchronizer(
            [self.pcd_sub, self.pose_sub], 
            queue_size=50, 
            slop=0.5  # 0.5초 이내 오차 허용 (동기화)
        )
        self.sync.registerCallback(self.sync_callback)

        # [Async Topic] obj_marker : Loose Sync (Nearest Search)
        self.obj_sub = self.create_subscription(
            MarkerArray, 
            self.cfg.object_marker_sub_topic,
            self.obj_callback, 
            10
        )

        # 객체 데이터 버퍼링용 Deque
        self.obj_queue = deque(maxlen=50)
        self.lock = threading.Lock()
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
                # 안전하게 첫 번째 마커의 시간을 참조하거나, msg 자체 속성 확인
                if hasattr(msg, 'header'):
                    msg_time = Time.from_msg(msg.header.stamp).nanoseconds
                elif msg.markers and hasattr(msg.markers[0].header, 'stamp'):
                     msg_time = Time.from_msg(msg.markers[0].header.stamp).nanoseconds
                else:
                    # 타임스탬프 없으면 건너뜀
                    continue

                diff = abs(msg_time - target_time_nanosec)
                
                if diff < min_diff:
                    min_diff = diff
                    best_msg = msg

        return best_msg

    def sync_callback(self, pcd_msg, pose_msg):
        """
        동기화된 Pcd, Pose를 받고, 시간대가 맞는 Obj를 찾아 전체 파이프라인 실행
        """
        # 1. Match Object Data
        current_time = Time.from_msg(pcd_msg.header.stamp)
        target_nanosec = current_time.nanoseconds
        
        obj_msg = self.get_nearest_obj_msg(target_nanosec)
        if obj_msg is None:
            obj_msg = MarkerArray() # 데이터 없으면 빈 배열
        
        stamp = pcd_msg.header.stamp
        
        # 2. Publish TF & Pose
        self.publish_tf(pose_msg)
        
        # 3. Prepare Tracking Data
        pose_mat = pose_to_matrix(pose_msg.pose)
        sensor_pos = np.array([pose_msg.pose.position.x, pose_msg.pose.position.y, pose_msg.pose.position.z])
        
        # [Visualizer] Sensor Range (R_max)
        self.viz.publish_sensor_range(sensor_pos, self.cfg.risk.r_max, stamp)
        
        # 4. Run Tracker
        local_boxes = marker_array_to_boxes(obj_msg)
        scores = np.ones(len(local_boxes)) if len(local_boxes) > 0 else np.array([])
        
        tracked_boxes, tracked_ids = self.tracker.tracking(
            local_boxes, scores=scores, pose=pose_mat, timestamp=self.frame_count
        )
        
        # [Visualizer] Tracking Results
        if len(tracked_boxes) > 0:
            self.viz.publish_tracked_markers(tracked_boxes, tracked_ids, stamp)
            
        self.viz.publish_trajectories(self.tracker, stamp)
        
        # 5. PCL Processing & Risk Analysis
        points_struct = self.pointcloud2_to_numpy(pcd_msg)
        if points_struct is not None:
            # 5-1. Filter & Create BEV PCL
            indices = self.filter_points(points_struct)
            filtered = np.delete(points_struct, indices)
            xyz_map = np.vstack((filtered['x'], filtered['y'], filtered['z'])).T
            
            # Publish /map_pcd (Flattened Z)
            bev_pts = xyz_map.copy()
            bev_pts[:, 2] = 0.0
            self.publish_pcd(bev_pts, stamp)
            
            # 5-2. Analyze Occlusion
            bev_grid = self.analyzer.analyze(xyz_map, sensor_pos)
            
            # [Visualizer] BEV Grid (with dynamic sensor mask)
            sensor_range_mask = self.updater.get_sensor_range_mask(sensor_pos[:2])
            self.viz.publish_bev_grid(bev_grid, sensor_range_mask, stamp)
            
            # 5-3. Risk Update
            prob_grid, c1, c2, c3 = self.updater.update(
                bev_grid, self.tracker, sensor_pos, 
                self.cfg.risk.covariance_inflation_factor
            )
            
            # 5-4. Evaluation & Final Vis
            # Frame Count가 0일 때 초기화 로직이 EvaluationTracker 내부에 있음
            self.eval_tracker.update(self.frame_count, prob_grid, c1, c2, c3)
            
            self.viz.publish_final_heatmap(prob_grid, stamp)
            self.viz.publish_frame_text(self.frame_count, stamp)
            self.viz.publish_evaluation_cells(self.eval_tracker.cell_coords, stamp)

        # 6. Increment Frame Count (End of Cycle)
        self.frame_count += 1

    def publish_tf(self, pose_msg):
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
        dtype = [('x', '<f4'), ('y', '<f4'), ('z', '<f4')]
        try:
            data = np.frombuffer(msg.data, dtype=np.uint8).reshape(-1, msg.point_step)
            return data[:, :12].view(dtype=dtype).reshape(-1)
        except Exception:
            return None

    def filter_points(self, points):
        z = points['z']
        x = points['x']
        y = points['y']
        # ROI & Noise Filtering
        mask = (z <= -1.3) | (z >= 4.0) | ((z >= -0.65) & (z <= 0.58)) | ((x**2 + y**2 + z**2) < 1.96)
        return np.where(mask)[0]

    def publish_pcd(self, points, stamp):
        msg = PointCloud2()
        msg.header.stamp = stamp
        msg.header.frame_id = self.cfg.point_cloud_map_pub_topic_frame
        msg.height = 1
        msg.width = len(points)
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1)
        ]
        msg.point_step = 12
        msg.row_step = 12 * len(points)
        msg.data = points.astype(np.float32).tobytes()
        self.pcd_pub.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = RiskEstimationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Save graph on exit
        node.eval_tracker.save_plot()
        node.destroy_node()
        rclpy.shutdown()