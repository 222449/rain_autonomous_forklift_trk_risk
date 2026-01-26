import numpy as np
import time

class RiskGridUpdater:
    """
    센싱 불가능한 영역과 추적된 객체 정보를 바탕으로 BEV 그리드의 위험도를 확률(0~1) 사이로 업데이트하는 클래스.
    """
    def __init__(self, resolution, origin_2d, width, height,
                 chi2_threshold=5.99, R_max=20.0, initial_prob=0.5, epsilon=1e-3):
        """
        위험도 그리드 업데이터 초기화
        Args:
            resolution (float): 그리드 해상도 (m)
            origin_2d (np.ndarray): 그리드 원점 [x, y]
            width (int): 그리드 너비 (셀 개수)
            height (int): 그리드 높이 (셀 개수)
            chi2_threshold (float): 2자유도 신뢰도 95% 기준 카이제곱 임계값 (마할라노비스 거리 제곱 비교용)
            R_max (float): 최대 센서 거리 (m)
            initial_prob (float): 그리드 셀의 초기 위험 확률
            epsilon (float): 0 또는 1에 가까운 확률/Odds 계산 시 안정성을 위한 작은 값
        """
        self.resolution = resolution
        self.origin_2d = origin_2d
        self.width = width
        self.height = height
        self.chi2_threshold = chi2_threshold
        self.R_max = max(R_max, epsilon)
        self.epsilon = epsilon
        
        self.MAX_ODDS = (1.0 - self.epsilon) / self.epsilon # NaN 방지
        
        # 내부 변수 초기화
        self.prob_grid = np.full((height, width), initial_prob, dtype=np.float32)

        # 그리드 셀 실제 중심 좌표 미리 계산
        x_coords = origin_2d[0] + (np.arange(width) + 0.5) * resolution # 셀 중심 x 좌표 계산
        y_coords = origin_2d[1] + (np.arange(height) + 0.5) * resolution # 셀 중심 y 좌표 계산
        cell_centers_x, cell_centers_y = np.meshgrid(x_coords, y_coords, indexing='xy') # 셀 중심 좌표 그리드 생성
        self.cell_centers = np.stack((cell_centers_x, cell_centers_y), axis=-1) # (height, width, 2) 형태로 스택

        print(f"[INFO] [RiskGridUpdater]: ({height}, {width}) 그리드 업데이터 초기화 완료.")

    def get_sensor_range_mask(self, sensor_pos_2d):
        """센서 2D 위치를 기준으로 R_max 범위 마스크를 계산하여 반환"""
        dist_sensor_cell = np.linalg.norm(self.cell_centers - sensor_pos_2d, axis=2) # 각 셀 중심과 센서 위치 간 거리
        sensor_range_mask = (dist_sensor_cell <= self.R_max) # 센서 범위 마스크
        return sensor_range_mask
    
    def _prob_to_odds(self, p):
        """확률을 Odds로 변환"""
        p_clamped = np.clip(p, self.epsilon, 1.0 - self.epsilon) # 확률이 0 또는 1에 매우 가까울 때 무한대/0 오류 방지
        return p_clamped / (1.0 - p_clamped)

    def _odds_to_prob(self, o):
        """Odds를 확률로 변환"""
        o_clamped = np.maximum(o, self.epsilon) # Odds가 매우 클 때 오류 방지
        return o_clamped / (1.0 + o_clamped)

    def update(self, occlusion_grid, tracker, sensor_pos_map_frame, covariance_inflation_factor):
        """
        시간에 따른 위험도 그리드 업데이트
        Args:
            occlusion_grid (np.ndarray): (height, width) 사각지대 맵 (0: Visible, 1: Occluded)
            tracker (Tracker3D): 'active_trajectories' 포함 객체 추적기
            sensor_pos_map_frame (np.ndarray): 센서 위치 [x, y, z] (map frame)
            covariance_inflation_factor (float): 공분산 행렬 확대 계수
        """
        # print("Risk Grid Update 시작...")
        start_time = time.time()

        # --- 1. 이전 시점 Odds 계산 (Prior Odds) ---
        odds_t_minus_1 = self._prob_to_odds(self.prob_grid)

        # --- 2. 객체 정보 추출 ---
        active_tracks = tracker.active_trajectories
        object_data = [] 

        if len(active_tracks) > 0:
            for track_id, trajectory_obj in active_tracks.items():
                # 최신 타임스탬프 조회
                last_timestamp = max(trajectory_obj.trajectory.keys())
                state_obj = trajectory_obj.trajectory[last_timestamp]
                
                # 유령 트랙 제외
                if state_obj.updated_state is None:
                    continue
                
                state_vec = state_obj.updated_state # 최신 상태 벡터
                cov_matrix = state_obj.updated_covariance # 최신 공분산 행렬

                if state_vec is None or cov_matrix is None: # 최신 상태 벡터나 공분산 행렬이 없으면 건너뜀
                    continue

                pos = state_vec[0:2].flatten() # 2D 위치 (x,y)
                cov_2x2 = cov_matrix[0:2, 0:2] # 2x2 위치 공분산 행렬 

                # 공분산 행렬 확대
                inflated_cov_2x2 = cov_2x2 * covariance_inflation_factor

                try:
                    inv_cov = np.linalg.inv(inflated_cov_2x2 + np.eye(2) * self.epsilon) # 역행렬 계산
                    object_data.append({'id': track_id, 'pos': pos, 'inv_cov': inv_cov}) # 객체 데이터 저장
                except np.linalg.LinAlgError:
                    print(f"Warning: 객체 {track_id}의 공분산 행렬 역행렬 계산 불가. 건너뜁니다.")
                    continue

        # --- 3. Update Factor 계산 ---
        update_factor_grid = np.ones((self.height, self.width), dtype=np.float32) # 초기값 1.0
        sensor_pos_2d = sensor_pos_map_frame[:2] # 센서 2D 위치
        
        # 마할라노비스 거리 계산
        obj_positions = np.array([obj['pos'] for obj in object_data]) if object_data else np.zeros((0, 2)) # 객체 2D 위치 배열 (num_objs, 2)
        diff_cell_obj = self.cell_centers[:, :, np.newaxis, :] - obj_positions[np.newaxis, np.newaxis, :, :]

        mahalanobis_square = np.zeros((self.height, self.width, len(object_data)))
        
        for k, obj in enumerate(object_data):
            # 마할라노비스 거리 계산
            temp = np.einsum('ijk,kl->ijl', diff_cell_obj[:,:,k,:], obj['inv_cov'])
            mahalanobis_square[:, :, k] = np.einsum('ijk,ijk->ij', temp, diff_cell_obj[:,:,k,:])

        # --- 센서 범위 마스크 생성 ---
        dist_sensor_cell = np.linalg.norm(self.cell_centers - sensor_pos_2d, axis=2) # 각 셀 중심과 센서 위치 간 거리
        sensor_range_mask = (dist_sensor_cell <= self.R_max) # 센서 범위(R_max) 내에 있는 셀 마스크

        # --- 셀 상태에 따라 Update Factor 계산 ---
        # Case 1: 센싱 불가능 영역 - 위험도 유지 (R_max 범위 외 OR (R_max 범위 내 & 사각지역))
        occluded_by_obstacle_mask = (occlusion_grid == 1) # 장애물에 의해 가려진 셀 마스크
        case1_mask = (~sensor_range_mask) | (sensor_range_mask & occluded_by_obstacle_mask)
        update_factor_grid[case1_mask] = 1.0

        # 센싱 가능한 영역 = (R_max 범위 내 & 장애물에 가려지지 않음)
        visible_mask = sensor_range_mask & (~occluded_by_obstacle_mask)

        # Case 2: 위험도 증가 (센싱 가능 & 객체 공분산 범위 내)
        inside_cov_mask_per_obj = (mahalanobis_square <= self.chi2_threshold) # 각 객체별로 마할라노비스 거리 제곱이 임계값 이하인 셀 마스크
        inside_cov_mask_any = np.any(inside_cov_mask_per_obj, axis=2) # 하나라도 범위 내 객체가 있는 경우
        case2_mask = visible_mask & inside_cov_mask_any
        
        # 위험도 증가 로직
        u_k_all = 1.0 + np.exp(-0.5 * mahalanobis_square) # 한 객체가 부여하는 위험도에 대한 u_k 값 (height, width, num_objs)
        u_k_masked = np.where(inside_cov_mask_per_obj, u_k_all, 1.0) # 각 객체별로 마할라노비스 거리 범위 내인 경우에만 u_k_all 배열 적용 (False인 경우 1.0 으로 설정)
        product_u_k = np.prod(u_k_masked, axis=2) # 각 객체에 대해 u_k 값 곱셈 수행
        update_factor_grid[case2_mask] = product_u_k[case2_mask] # Update Factor > 1

        # Case 3: 위험도 감소 (센싱 가능 & 공분산 범위 외)
        case3_mask = visible_mask & (~inside_cov_mask_any)

        # 센서 거리 기반 신뢰도를 반영한 위험도 감소
        dist_sensor_cell_clipped = np.clip(dist_sensor_cell, self.epsilon, self.R_max) # 0 거리 방지
        U_decrease_scaled = dist_sensor_cell_clipped / self.R_max # (0.0 ~ 1.0)
        U_decrease_clamped = np.clip(U_decrease_scaled, self.epsilon, 1.0 - self.epsilon) # (0, 1) 범위로 클램핑
        update_factor_grid[case3_mask] = U_decrease_clamped[case3_mask] # Update Factor < 1

        # --- 4. Odds 업데이트 ---
        odds_t = update_factor_grid * odds_t_minus_1
        odds_t_clamped = np.clip(odds_t, self.epsilon, self.MAX_ODDS)
        
        # --- 5. 확률 변환 ---
        prob_t = self._odds_to_prob(odds_t_clamped)
        self.prob_grid = np.clip(prob_t, self.epsilon, 1.0 - self.epsilon) # 확률 값을 (0, 1) 범위로 클램핑하여 0이 되는 것을 방지

        # print(f"Risk Grid Update 완료 (소요 시간: {time.time() - start_time:.4f}초)")
        
        return self.prob_grid, case1_mask, case2_mask, case3_mask