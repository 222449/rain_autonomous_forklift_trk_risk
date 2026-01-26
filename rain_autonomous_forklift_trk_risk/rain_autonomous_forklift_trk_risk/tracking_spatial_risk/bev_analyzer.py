import numpy as np
import cv2

class GridAnalyzer:
    """
    1. 장애물 충돌 지점 찾기
    2. 센서부터 충돌 지점까지 line을 사용해 두껍게 그리기
    """
    VISIBLE = 0    # 센싱 가능 영역 (안전)
    OCCLUDED = 1   # 센싱 불가능 영역 (미지/장애물 뒤)
    OBSTACLE_VAL = 2 # 내부 연산용 장애물 마커

    def __init__(self, resolution, fixed_origin_2d=None, fixed_width=None, fixed_height=None):
        if fixed_origin_2d is None or fixed_width is None or fixed_height is None:
            raise ValueError("GridAnalyzer 고정 그리드 매개변수가 필요합니다!")

        self.resolution = resolution
        self.grid_origin_2d = fixed_origin_2d
        self.grid_width = fixed_width
        self.grid_height = fixed_height
        self.occlusion_grid = None
        
        # Ray 두께
        self.ray_thickness = 2

        print(f"[INFO] [GridAnalyzer]: 고정 그리드 ({self.grid_height}, {self.grid_width}) 초기화 완료.")

    def world_to_grid_2d(self, points_xy):
        """월드 좌표(m)를 2D 그리드 인덱스(col, row)로 변환"""
        if points_xy.ndim == 1:
            points_xy = points_xy.reshape(1, -1)
        indices = np.floor((points_xy - self.grid_origin_2d) / self.resolution).astype(int) # 2D 그리드 인덱스 변환
        return indices

    def analyze(self, pcd_map_frame, sensor_pos_map_frame):
        """
        1. 장애물 맵 생성
        2. 장애물 충돌 지점 탐색
        3. 센서~충돌지점 구간을 cv2.line으로 그리기
        """
        # 1. 초기화 (모두 OCCLUDED)
        self.occlusion_grid = np.full((self.grid_height, self.grid_width), self.OCCLUDED, dtype=np.int8)

        # 2. 센서 위치 그리드 변환
        sensor_xy = sensor_pos_map_frame[:2] # (x, y)
        sensor_idx = self.world_to_grid_2d(sensor_xy).flatten()
        sensor_col, sensor_row = int(sensor_idx[0]), int(sensor_idx[1]) # (col, row)

        # 센서 위치 클리핑 및 범위 확인
        s_pt_clipped = (np.clip(sensor_col, 0, self.grid_width-1),
                        np.clip(sensor_row, 0, self.grid_height-1))
        
        sensor_in_grid = (0 <= sensor_col < self.grid_width) and (0 <= sensor_row < self.grid_height) # 센서가 그리드 내에 있는지 여부

        # 3. 장애물 셀 식별
        obs_xy = pcd_map_frame[:, :2] # (x, y)
        obs_grid_indices = self.world_to_grid_2d(obs_xy) # (col, row)

        valid_mask = (obs_grid_indices[:, 0] >= 0) & (obs_grid_indices[:, 0] < self.grid_width) & \
                     (obs_grid_indices[:, 1] >= 0) & (obs_grid_indices[:, 1] < self.grid_height) # 유효한 그리드 인덱스 필터링
        valid_obs_indices = obs_grid_indices[valid_mask] # 유효한 장애물 그리드 인덱스

        # 중복되는 장애물 인덱스 제거
        unique_obs_indices = np.unique(valid_obs_indices, axis=0)

        # 장애물 맵 생성 (충돌 감지를 위한 이진 맵)
        obstacle_map = np.zeros((self.grid_height, self.grid_width), dtype=np.int8) # 0으로 초기화
        obstacle_map[unique_obs_indices[:, 1], unique_obs_indices[:, 0]] = 1 # 장애물 셀 1로 마킹
        
        # 센서 위치는 장애물 아님
        if sensor_in_grid:
            obstacle_map[sensor_row, sensor_col] = 0 

        # 4. Ray-Casting (Collision Check + 선 그리기)
        vis_map = np.zeros((self.grid_height, self.grid_width), dtype=np.uint8) # 시각화 맵 초기화
        
        # 각 장애물에 대해 센서에서 장애물까지 선 그리기
        for obs in unique_obs_indices:
            target_col, target_row = obs[0], obs[1]
            
            # (A) 충돌 지점 계산을 위한 얇은 선 좌표 생성
            line_cols, line_rows = self.get_line_coords(sensor_col, sensor_row, target_col, target_row)
            
            valid_line = (line_cols >= 0) & (line_cols < self.grid_width) & \
                         (line_rows >= 0) & (line_rows < self.grid_height) # 유효한 선 좌표 필터링
            line_cols = line_cols[valid_line] # 유효한 열 좌표
            line_rows = line_rows[valid_line] # 유효한 행 좌표
            
            if len(line_cols) == 0:
                continue

            # (B) 장애물 충돌 검사
            path_values = obstacle_map[line_rows, line_cols] # 선을 따라 장애물 값 추출
            
            # 끝점 결정
            end_col, end_row = target_col, target_row # 기본: 장애물까지
            
            if np.any(path_values == 1): # 충돌 지점이 있는 경우
                first_hit_idx = np.argmax(path_values == 1)
                # 충돌한 지점 좌표 가져오기
                end_col = line_cols[first_hit_idx]
                end_row = line_rows[first_hit_idx]
            
            # (C) 센서 위치부터 계산된 끝점까지 선 그리기 - 두께를 주어 빈 공간 메우기
            cv2.line(vis_map, 
                     s_pt_clipped, 
                     (int(end_col), int(end_row)), 
                     color=1,
                     thickness=self.ray_thickness)

        # 5. 결과 적용
        self.occlusion_grid[vis_map == 1] = self.VISIBLE # 센싱 가능 영역 마킹
        
        # 6. 장애물 셀 복원 (장애물 마킹)
        self.occlusion_grid[unique_obs_indices[:, 1], unique_obs_indices[:, 0]] = self.OCCLUDED
        
        # 센서 위치는 VISIBLE로 설정
        if sensor_in_grid:
            self.occlusion_grid[sensor_row, sensor_col] = self.VISIBLE

        return self.occlusion_grid # 최종 occlusion 그리드 반환

    def get_line_coords(self, x1, y1, x2, y2):
        """Bresenham 알고리즘 (얇은 선 좌표 반환)"""
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        
        num_points = max(dx, dy) + 1 # 포인트 수 계산
        
        if num_points <= 0:
            return np.array([x1]), np.array([y1])

        cols = np.linspace(x1, x2, num_points).round().astype(int)
        rows = np.linspace(y1, y2, num_points).round().astype(int)
        
        return cols, rows