import numpy as np
import time

class RiskGridUpdater:
    """
    센싱 불가능한 영역과 추적된 객체 정보를 바탕으로 BEV 그리드의 위험도를 확률(0~1) 사이로 업데이트하는 클래스.
    """
    def __init__(self, resolution, origin_2d, width, height,
                 chi2_threshold=5.99, R_max=15.0, initial_prob=0.5, epsilon=1e-3):
        self.resolution = resolution
        self.origin_2d = origin_2d
        self.width = width
        self.height = height
        self.chi2_threshold = chi2_threshold
        self.R_max = max(R_max, epsilon)
        self.epsilon = epsilon
        
        self.MAX_ODDS = (1.0 - self.epsilon) / self.epsilon 
        
        # 내부 변수 초기화
        self.prob_grid = np.full((height, width), initial_prob, dtype=np.float32) 

        # 그리드 셀 중심 좌표 미리 계산
        x_coords = origin_2d[0] + (np.arange(width) + 0.5) * resolution 
        y_coords = origin_2d[1] + (np.arange(height) + 0.5) * resolution 
        cell_centers_x, cell_centers_y = np.meshgrid(x_coords, y_coords, indexing='xy')
        self.cell_centers = np.stack((cell_centers_x, cell_centers_y), axis=-1) 

        print(f"[INFO] [RiskGridUpdater]: ({height}, {width}) 그리드 업데이터 초기화 완료.")

    def get_sensor_range_mask(self, sensor_pos_2d):
        """센서 2D 위치를 기준으로 R_max 범위 마스크를 계산하여 반환"""
        dist_sensor_cell = np.linalg.norm(self.cell_centers - sensor_pos_2d, axis=2)
        sensor_range_mask = (dist_sensor_cell <= self.R_max)
        return sensor_range_mask
    
    def _prob_to_odds(self, p):
        """확률을 Odds로 변환"""
        p_clamped = np.clip(p, self.epsilon, 1.0 - self.epsilon)
        return p_clamped / (1.0 - p_clamped)

    def _odds_to_prob(self, o):
        """Odds를 확률로 변환"""
        o_clamped = np.maximum(o, self.epsilon)
        return o_clamped / (1.0 + o_clamped)

    def update(self, occlusion_grid, tracker, sensor_pos_map_frame, covariance_inflation_factor):
        """
        시간에 따른 위험도 그리드 업데이트
        """
        print("Risk Grid Update 시작...")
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
                
                state_vec = state_obj.updated_state
                cov_matrix = state_obj.updated_covariance

                if state_vec is None or cov_matrix is None:
                    continue

                # [중요] np.array 리팩토링 대응: .A1 제거
                pos = state_vec[0:2].flatten() # (2,)
                cov_2x2 = cov_matrix[0:2, 0:2] # (2, 2)

                # 공분산 행렬 확대
                inflated_cov_2x2 = cov_2x2 * covariance_inflation_factor

                try:
                    inv_cov = np.linalg.inv(inflated_cov_2x2 + np.eye(2) * self.epsilon)
                    object_data.append({'id': track_id, 'pos': pos, 'inv_cov': inv_cov})
                except np.linalg.LinAlgError:
                    print(f"Warning: 객체 {track_id}의 공분산 행렬 역행렬 계산 불가. 건너뜁니다.")
                    continue

        # --- 3. Update Factor 계산 ---
        update_factor_grid = np.ones((self.height, self.width), dtype=np.float32)
        sensor_pos_2d = sensor_pos_map_frame[:2]
        
        # 마할라노비스 거리 계산
        obj_positions = np.array([obj['pos'] for obj in object_data]) if object_data else np.zeros((0, 2))
        diff_cell_obj = self.cell_centers[:, :, np.newaxis, :] - obj_positions[np.newaxis, np.newaxis, :, :]

        mahalanobis_square = np.zeros((self.height, self.width, len(object_data)))
        
        for k, obj in enumerate(object_data):
            # Einsum을 이용한 마할라노비스 거리 계산
            temp = np.einsum('ijk,kl->ijl', diff_cell_obj[:,:,k,:], obj['inv_cov'])
            mahalanobis_square[:, :, k] = np.einsum('ijk,ijk->ij', temp, diff_cell_obj[:,:,k,:])

        # --- 센서 범위 마스크 생성 ---
        dist_sensor_cell = np.linalg.norm(self.cell_centers - sensor_pos_2d, axis=2)
        sensor_range_mask = (dist_sensor_cell <= self.R_max)

        # --- 셀 상태에 따라 Update Factor 계산 ---
        # Case 1: 센싱 불가능 영역 - 위험도 유지
        occluded_by_obstacle_mask = (occlusion_grid == 1)
        case1_mask = (~sensor_range_mask) | (sensor_range_mask & occluded_by_obstacle_mask)
        update_factor_grid[case1_mask] = 1.0

        # 센싱 가능한 영역
        visible_mask = sensor_range_mask & (~occluded_by_obstacle_mask)

        # Case 2: 위험도 증가 (센싱 가능 & 객체 공분산 범위 내)
        inside_cov_mask_per_obj = (mahalanobis_square <= self.chi2_threshold)
        inside_cov_mask_any = np.any(inside_cov_mask_per_obj, axis=2)
        case2_mask = visible_mask & inside_cov_mask_any
        
        u_k_all = 1.0 + np.exp(-0.5 * mahalanobis_square)
        u_k_masked = np.where(inside_cov_mask_per_obj, u_k_all, 1.0)
        product_u_k = np.prod(u_k_masked, axis=2)
        update_factor_grid[case2_mask] = product_u_k[case2_mask]

        # Case 3: 위험도 감소 (센싱 가능 & 공분산 범위 외)
        case3_mask = visible_mask & (~inside_cov_mask_any)

        dist_sensor_cell_clipped = np.clip(dist_sensor_cell, self.epsilon, self.R_max)
        U_decrease_scaled = dist_sensor_cell_clipped / self.R_max
        U_decrease_clamped = np.clip(U_decrease_scaled, self.epsilon, 1.0 - self.epsilon)
        update_factor_grid[case3_mask] = U_decrease_clamped[case3_mask]

        # --- 4. Odds 업데이트 ---
        odds_t = update_factor_grid * odds_t_minus_1
        odds_t_clamped = np.clip(odds_t, self.epsilon, self.MAX_ODDS)
        
        # --- 5. 확률 변환 ---
        prob_t = self._odds_to_prob(odds_t_clamped)
        self.prob_grid = np.clip(prob_t, self.epsilon, 1.0 - self.epsilon)

        print(f"Risk Grid Update 완료 (소요 시간: {time.time() - start_time:.4f}초)")
        
        return self.prob_grid, case1_mask, case2_mask, case3_mask