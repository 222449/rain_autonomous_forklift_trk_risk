import numpy as np

"""3D Bounding Box 관련 연산 함수 모음"""

def convert_bbs_type(boxes, input_box_type):
    """
    다양한 Bbox 형식을 통일된 형식(x,y,z,l,w,h,yaw)으로 변환
    """
    boxes = np.array(boxes)
    assert input_box_type in ["Kitti", "OpenPCDet", "Waymo"], 'Unsupported input box type!'

    if input_box_type in ["OpenPCDet", "Waymo"]:
        return boxes # 이미 (x,y,z,l,w,h,yaw) 형태임

    if input_box_type == "Kitti":
        # Kitti Format: (h, w, l, x, y, z, yaw) -> Target: (x, y, z, l, w, h, yaw)
        
        new_boxes = np.zeros_like(boxes)
        
        new_boxes[:, 0:3] = boxes[:, 3:6]  # x, y, z (3,4,5열 -> 0,1,2열)
        new_boxes[:, 3] = boxes[:, 2]      # l (2열 -> 3열)
        new_boxes[:, 4] = boxes[:, 1]      # w (1열 -> 4열)
        new_boxes[:, 5] = boxes[:, 0]      # h (0열 -> 5열)
        
        # Yaw 변환: (pi - yaw) + pi/2 (KITTI 좌표계 -> 일반 좌표계 변환)
        new_boxes[:, 6] = (np.pi - boxes[:, 6]) + np.pi / 2
        
        # Z축 보정: KITTI는 바닥면 중심, 여기서는 Bbox 중심 필요 (h/2 만큼 올림)
        new_boxes[:, 2] += boxes[:, 0] / 2
        
        return new_boxes

def get_registration_angle(mat):
    """Pose 행렬에서 Yaw 각도 추출"""
    cos_theta = mat[0, 0]
    sin_theta = mat[1, 0]
    # [ cosθ  -sinθ ]
    # [ sinθ   cosθ ]
    if cos_theta < -1:
        cos_theta = -1
    if cos_theta > 1:
        cos_theta = 1
        
    theta_cos = np.arccos(cos_theta) # 0~pi 범위로 조정

    if sin_theta >= 0:
        return theta_cos # 그대로 값 사용
    else:
        return 2 * np.pi - theta_cos # 2pi - theta_cos 값 사용

def register_bbs(boxes, pose):
    """
    Local 좌표계의 Bbox들을 Global 좌표계로 변환
    (Tracking 결과를 Global 좌표계로 통일하여 수행하기 위함)
    """
    if pose is None:
        return boxes

    ang = get_registration_angle(pose) # Pose에서 Yaw 추출
    
    # XYZ 좌표에 대한 Homogeneous Coordinates 생성 (N, 4)
    ones = np.ones((boxes.shape[0], 1))
    box_xyz = boxes[:, 0:3] # x,y,z 좌표에 해당되는 모든 행 추출
    box_xyz1 = np.concatenate([box_xyz, ones], axis=1) 
    
    # 변환 행렬 적용: (N,4) @ (4,4).T -> (N,4)
    box_world = box_xyz1 @ pose.T 
    
    boxes[:, 0:3] = box_world[:, 0:3] # XYZ 업데이트
    boxes[:, 6] += ang # Yaw 업데이트
    
    return boxes

# def corners3d_to_img_boxes(P2, corners3d):
#     """
#     3D Bbox의 꼭짓점들을 2D 이미지 평면에 투영하여 2D Bbox 좌표 반환
#     :param corners3d: (N, 8, 3)
#     :param P2: (3, 4) Projection Matrix
#     """
#     sample_num = corners3d.shape[0]
#     corners3d_hom = np.concatenate((corners3d, np.ones((sample_num, 8, 1))), axis=2)  # (N, 8, 4)

#     # 투영 수행: (N, 8, 4) @ (4, 3) -> (N, 8, 3)
#     img_pts = corners3d_hom @ P2.T 

#     z = img_pts[:, :, 2:3]
#     x = img_pts[:, :, 0:1] / z
#     y = img_pts[:, :, 1:2] / z
    
#     # 마지막 차원 제거: (N, 8)
#     x = x.squeeze(-1)
#     y = y.squeeze(-1)

#     x1, y1 = np.min(x, axis=1), np.min(y, axis=1) # Min X, Y
#     x2, y2 = np.max(x, axis=1), np.max(y, axis=1) # Max X, Y

#     img_boxes = np.stack([x1, y1, x2, y2], axis=1) # (N, 4)
    
#     # 이미지 범위(예: 1242x375) 내로 클리핑
#     img_boxes[:, 0] = np.clip(img_boxes[:, 0], 0, 1242 - 1)
#     img_boxes[:, 1] = np.clip(img_boxes[:, 1], 0, 375 - 1)
#     img_boxes[:, 2] = np.clip(img_boxes[:, 2], 0, 1242 - 1)
#     img_boxes[:, 3] = np.clip(img_boxes[:, 3], 0, 375 - 1)

#     return img_boxes

# def bb3d_2_bb2d(bb3d, P2):
#     """3D Bbox 1개를 2D 이미지 박스로 변환"""
#     x, y, z, l, w, h, yaw = bb3d
    
#     # 회전 변환을 위한 cos, sin
#     c = np.cos(np.pi - yaw)
#     s = np.sin(np.pi - yaw)
    
#     # 3D Bbox의 8개 꼭짓점 좌표 (Local)
#     x_corners = [l/2, l/2, -l/2, -l/2, l/2, l/2, -l/2, -l/2]
#     y_corners = [0, 0, 0, 0, -h, -h, -h, -h]
#     z_corners = [w/2, -w/2, w/2, -w/2, w/2, -w/2, w/2, -w/2]
    
#     corners = np.vstack([x_corners, y_corners, z_corners]) # (3, 8)
    
#     # 회전 행렬 (R)
#     R = np.array([[c, 0, -s],
#                   [0, 1, 0],
#                   [s, 0, c]])
    
#     # 좌표 변환: R * corners + Translation
#     corners_global = R @ corners # (3, 8)
#     corners_global[0, :] += x
#     corners_global[1, :] += y
#     corners_global[2, :] += z
    
#     corners_global = corners_global.T # (8, 3)
    
#     # 배치 차원 추가 후 투영 함수 호출
#     corners_global = corners_global[np.newaxis, ...] # (1, 8, 3)
    
#     box = corners3d_to_img_boxes(P2, corners_global)
#     return box