import numpy as np
from geometry_msgs.msg import Pose
from visualization_msgs.msg import MarkerArray
from scipy.spatial.transform import Rotation as R
import math

def pose_to_matrix(pose: Pose) -> np.ndarray:
    """ geometry_msgs.msg.Pose를 4x4 변환 행렬로 변환 """
    position = np.array([pose.position.x, pose.position.y, pose.position.z])
    orientation = np.array([
        pose.orientation.x,
        pose.orientation.y,
        pose.orientation.z,
        pose.orientation.w
    ])
    
    rotation_matrix = R.from_quat(orientation).as_matrix() # 3x3 회전 행렬 생성
    
    transformation_matrix = np.eye(4) # 4x4 단위 행렬 생성
    transformation_matrix[:3, :3] = rotation_matrix
    transformation_matrix[:3, 3] = position
    
    return transformation_matrix # 4x4 변환 행렬 반환

def marker_array_to_boxes(marker_array: MarkerArray) -> np.ndarray:
    """ 
    8개 꼭짓점(LINE_LIST)으로 구성된 MarkerArray를 (N, 7) 형태의 
    [x, y, z, l, w, h, yaw] Numpy 배열로 변환
    """
    boxes = []
    # Marker ID를 기준으로 꼭짓점을 그룹화
    marker_points = {}
    for marker in marker_array.markers:
        if marker.id not in marker_points:
            marker_points[marker.id] = []
        # 중복을 피하기 위해 points 리스트의 모든 점을 추가
        for p in marker.points:
            marker_points[marker.id].append([p.x, p.y, p.z])

    for marker_id in marker_points:
        # 중복된 꼭짓점 제거
        points = np.unique(np.array(marker_points[marker_id]), axis=0)
        
        if points.shape[0] != 8:
            continue

        # 1. 중심점(center) 계산
        center = np.mean(points, axis=0) # (x, y, z)
        x, y, z = center[0], center[1], center[2]

        # 2. 크기(dimensions) 계산 - Z축 기준으로 상단/하단 4개 점 분리
        points_sorted_z = points[points[:, 2].argsort()]
        bottom_points = points_sorted_z[:4, :2] # XY 평면만 사용
        
        # 가로(w), 세로(l) 계산을 위해 기준점 설정
        p0 = bottom_points[0]
        dists = np.linalg.norm(bottom_points - p0, axis=1)
        
        # p0에서 가장 먼 점은 대각선에 위치
        p_diag_idx = np.argmax(dists)
        # 나머지 두 점
        other_indices = [i for i in range(4) if i != 0 and i != p_diag_idx]
        
        # 두 인접변의 길이 계산
        edge1_len = dists[other_indices[0]] # p0에서 첫 번째 인접점까지 거리
        edge2_len = dists[other_indices[1]] # p0에서 두 번째 인접점까지 거리
        
        l = max(edge1_len, edge2_len) # 긴 쪽을 l (length)
        w = min(edge1_len, edge2_len) # 짧은 쪽을 w (width)
        h = np.max(points[:, 2]) - np.min(points[:, 2]) # 높이
        
        # 3. Yaw 계산
        # 가장 긴 변을 이루는 벡터 찾기
        vec1 = bottom_points[other_indices[0]] - p0 # p0에서 첫 번째 인접점으로부터의 벡터
        vec2 = bottom_points[other_indices[1]] - p0 # p0에서 두 번째 인접점으로부터의 벡터

        if edge1_len > edge2_len:
            yaw = math.atan2(vec1[1], vec1[0])
        else:
            yaw = math.atan2(vec2[1], vec2[0])

        boxes.append([x, y, z, l, w, h, yaw])
        
    return np.array(boxes) if boxes else np.zeros((0, 7))