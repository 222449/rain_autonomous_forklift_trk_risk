import numpy as np
from .object import Object

"""Kalman Filter 기반으로 객체의 생성, 예측, 업데이트, 종료 등을 관리"""
class Trajectory:
    def __init__(self, init_bb, init_features=None, init_score=None, init_timestamp=None,
                 label=None, tracking_features=False, bb_as_features=False, config=None):
        """
        하나의 객체에 대한 Trajectory를 생성하고 초기화하는 생성자
        """
        self.init_bb = np.array(init_bb)
        self.init_features = init_features
        self.init_score = init_score
        self.init_timestamp = init_timestamp
        self.label = label
        self.config = config

        self.tracking_bb_size = True # 바운딩 박스의 크기(w,h,l)와 방향(yaw)을 추적할지 여부
        self.tracking_features = tracking_features
        self.bb_as_features = bb_as_features
        
        # LiDAR 스캔 주기 (설정 파일에서 로드)
        self.scanning_interval = 1.0 / self.config.kalman_filter['lidar_scanning_frequency']

        # Bbox를 특징 벡터로 사용하도록 설정된 경우, 특징 벡터를 결합
        if self.bb_as_features:
            if self.init_features is None:
                self.init_features = self.init_bb
            else:
                self.init_features = np.concatenate([self.init_bb, init_features], axis=0)

        self.trajectory = {} # timestamp를 key로, Object 객체를 value로 하는 딕셔너리
        self.track_dim = self.compute_track_dim() # tracking 상태의 차원 계산 (9 + 4 + feature_dim)
        
        self.init_parameters() # 칼만 필터 매개변수 초기화
        self.init_trajectory() # trajectory 초기화 (초기 상태 벡터와 공분산 행렬 설정)

        self.consecutive_missed_num = 0 # 연속으로 탐지되지 않은 프레임 수
        self.first_updated_timestamp = init_timestamp
        self.last_updated_timestamp = init_timestamp

    def __len__(self):
        return len(self.trajectory) # 탐지된 프레임 수 반환

    def compute_track_dim(self):
        """tracking 차원 계산"""
        track_dim = 9  # x, y, z, vx, vy, vz, ax, ay, az
        if self.tracking_bb_size:
            track_dim += 4  # w, h, l, yaw
        if self.tracking_features and self.init_features is not None:
            track_dim += self.init_features.shape[0]
        return track_dim

    def init_parameters(self):
        """
        Initialize KF tracking parameters - 등가속도 운동으로 가정
        """
        self.A = np.eye(self.track_dim) # 상태 전이 행렬 A (단위 행렬로 초기화)
        self.Q = np.eye(self.track_dim) * self.config.kalman_filter['state_func_covariance'] # 프로세스 노이즈 공분산 행렬 Q
        self.R = np.eye(self.track_dim - 6) * self.config.kalman_filter['measure_func_covariance'] # 측정 노이즈 공분산 행렬 R
        self.B = np.zeros((self.track_dim - 6, self.track_dim)) # 측정 행렬 B (0으로 초기화)
        
        # 행렬 매핑
        self.B[0:3, :] = self.A[0:3, :] # 위치(x,y,z) 부분 매핑
        self.B[3:, :] = self.A[9:, :]   # 바운딩 박스 크기/방향 및 특징 벡터 부분 매핑

        velo_factor = self.scanning_interval # v = a * dt
        acce_factor = 0.5 * (self.scanning_interval ** 2) # s = 0.5 * a * dt^2

        # 상태 전이 행렬 A 설정 (등가속도 모델)
        # x_next = x + v*dt + 0.5*a*dt^2
        self.A[0:3, 3:6] = np.eye(3) * velo_factor # 다음 위치 += 현재 속도 * dt
        self.A[3:6, 6:9] = np.eye(3) * velo_factor # 다음 속도 += 현재 가속도 * dt
        self.A[0:3, 6:9] = np.eye(3) * acce_factor # 다음 위치 += 0.5 * 현재 가속도 * dt^2

        self.H = self.B.T # 관측 행렬 H (B의 전치 행렬) - 센서를 통해 직접 측정할 수 있는 값
        self.K = np.zeros((self.track_dim, self.track_dim)) # 초기 보정 행렬 K
        
        # Trajectory 첫 update 시 속도 추정을 위한 휴리스틱 초기화
        self.K[3, 0] = self.scanning_interval # vx
        self.K[4, 1] = self.scanning_interval # vy
        self.K[5, 2] = self.scanning_interval # vz

    def init_trajectory(self):
        """Input box들로 객체 state와 trajectory 초기화"""
        # 초기 상태 벡터 (속도, 가속도 제외)
        detected_state = np.zeros((self.track_dim - 6))
        detected_state[:3] = self.init_bb[:3] # x, y, z

        if self.tracking_bb_size:
            detected_state[3:7] = self.init_bb[3:7] # w, h, l, yaw
            if self.tracking_features and self.init_features is not None:
                detected_state[7:] = self.init_features[:]
        elif self.tracking_features and self.init_features is not None:
            detected_state[3:] = self.init_features[:]

        # 컬럼 벡터 형태 (D, 1)로 변환
        detected_state = detected_state.reshape(-1, 1)
        
        update_covariance = np.eye(self.track_dim) * 0.01 # 초기 공분산 행렬
        
        # 초기 상태 업데이트: X = H * Z (측정값을 상태 공간으로 매핑)
        update_state = self.H @ detected_state 

        object = Object()
        object.updated_state = update_state   # 최종 업데이트된 상태
        object.predicted_state = update_state # 예측된 상태 (초기에는 동일)
        object.detected_state = detected_state # 측정된 상태
        object.updated_covariance = update_covariance
        object.predicted_covariance = update_covariance
        object.prediction_score = 1.0  # 초기 예측 신뢰도
        object.score = self.init_score # 탐지 점수
        object.features = self.init_features

        self.trajectory[self.init_timestamp] = object

    def state_prediction(self, timestamp):
        """
        주어진 timestamp에서 객체 상태 예측 (객체가 현재 프레임에서 탐지되기 전 호출)
        """
        prev_timestamp = timestamp - 1
        
        # 이전 프레임의 객체 상태 가져오기
        previous_object = self.trajectory[prev_timestamp]

        if previous_object.updated_state is not None: # 이전 프레임에서 탐지된 경우
            prev_state = previous_object.updated_state
            prev_covariance = previous_object.updated_covariance
        else: # 이전 프레임에서 놓친 경우 -> 이전 예측값 사용
            prev_state = previous_object.predicted_state
            prev_covariance = previous_object.predicted_covariance

        # 예측 신뢰도(Score) 감소 로직
        decay = self.config.kalman_filter['prediction_score_decay']
        prev_prediction_score = previous_object.prediction_score
        
        # 이전 프레임에서 탐지되었다가 이번에 처음 놓친 경우, 신뢰도를 더 큰 폭으로 감소
        if (prev_timestamp in self.trajectory) and (self.trajectory[prev_timestamp].updated_state is not None):
             current_score = prev_prediction_score * (1.0 - decay * 15)
        else: # 이미 놓치고 있었거나 등등
             current_score = prev_prediction_score * (1.0 - decay)

        # 1. 상태 예측 (Prediction Step)
        # X_pred = A * X_prev (상태 전이 행렬 적용)
        current_pred_state = self.A @ prev_state
        
        # 2. 오차 공분산 예측
        # P_pred = A * P_prev * A.T + Q (불확실성 증가)
        current_pred_covariance = (self.A @ prev_covariance @ self.A.T) + self.Q

        new_obj = Object()
        new_obj.predicted_state = current_pred_state
        new_obj.predicted_covariance = current_pred_covariance
        new_obj.prediction_score = current_score
        
        self.trajectory[timestamp] = new_obj
        self.consecutive_missed_num += 1

    def sigmoid(self, x):
        return 1.0 / (1 + np.exp(-float(x)))

    def state_update(self, bb, features=None, score=None, timestamp=None):
        """
        Detection 정보(측정값)를 이용해 예측된 상태를 보정 (Update Step)
        """
        # Bbox를 특징 벡터로 사용하도록 설정된 경우, 특징 벡터를 결합
        if self.bb_as_features:
             if features is None:
                 features = bb
             else: 
                 features = np.concatenate([bb, features], axis=0)

        # 측정 벡터 Z 구성 (Detected State)
        detected_state = np.zeros(self.track_dim - 6) # 속도, 가속도 제외
        detected_state[:3] = bb[:3] # BBox의 x,y,z를 덮어씌워 초기화

        if self.tracking_bb_size: # 바운딩 박스의 크기와 방향(yaw)을 추적하는 경우
            detected_state[3:7] = bb[3:7] # BBox의 w,h,l,yaw를 덮어씌워 초기화
            if self.tracking_features:
                detected_state[7:] = features[:]
        elif self.tracking_features: # 특징 벡터만 추적하는 경우
            detected_state[3:] = features[:]

        detected_state = detected_state.reshape(-1, 1)

        # 현재 타임스탬프의 예측값 가져오기
        current_obj = self.trajectory[timestamp]
        predicted_state = current_obj.predicted_state # 예측 상태 X_pred
        predicted_covariance = current_obj.predicted_covariance # 예측 공분산 P_pred

        # Kalman Gain 계산
        # temp = B * P * B.T + R (Innovation Covariance)
        temp = (self.B @ predicted_covariance @ self.B.T) + self.R
        
        # KG = P * B.T * inv(temp) (Kalman Gain: 예측과 측정 중 어디를 더 믿을지 결정)
        KF_gain = predicted_covariance @ self.B.T @ np.linalg.inv(temp)

        # 상태 업데이트 (Correction)
        # Innovation = Z - B * X_pred (측정값과 예측값의 차이)
        innovation = detected_state - (self.B @ predicted_state)
        # X_new = X_pred + KG * Innovation
        updated_state = predicted_state + (KF_gain @ innovation)

        # 오차 공분산 업데이트
        # P_new = (I - KG * B) * P (불확실성 감소)
        I = np.eye(self.track_dim)
        updated_covariance = (I - (KF_gain @ self.B)) @ predicted_covariance

        # 최초 탐지 이후 '첫 번째' 업데이트인 경우에 대한 휴리스틱
        # (초기 속도 추정을 위해 위치 차이를 이용)
        if len(self.trajectory) == 2:
            prev_state = self.trajectory[timestamp - 1].updated_state
            term1 = self.H @ detected_state
            term2 = self.K @ (term1 - prev_state)
            updated_state = term1 + term2

        # 업데이트된 정보 저장
        current_obj.updated_state = updated_state
        current_obj.updated_covariance = updated_covariance
        current_obj.detected_state = detected_state
        current_obj.score = score
        current_obj.features = features
        
        # 예측 신뢰도(Score) 업데이트 로직
        decay = self.config.kalman_filter['prediction_score_decay']
        if self.consecutive_missed_num > 1:
            current_obj.prediction_score = 1.0 # 오래 놓쳤다 찾으면 초기화
        elif self.trajectory[timestamp - 1].updated_state is not None:
            # 연속 탐지 시 신뢰도 대폭 상승
            current_obj.prediction_score += decay * 10 * self.sigmoid(score)
        else:
            # 한 번 놓쳤다 다시 탐지되면 신뢰도 소폭 상승
            current_obj.prediction_score += decay * self.sigmoid(score)

        self.consecutive_missed_num = 0 # 미탐지 카운트 초기화
        self.last_updated_timestamp = timestamp

    # def filtering(self, config):
    #     """
    #     궤적 후처리: 중간에 누락된 Detection을 예측값으로 채우고 평탄화(Smoothing)
    #     """
    #     freq = config.kalman_filter['lidar_scanning_frequency']
    #     latency = config.latency
        
    #     wind_size = int(freq * latency)

    #     # 1. Global 방식 (latency < 0): 전체 궤적 처리 (실시간성 포기)
    #     if latency < 0:
    #         detected_cnt = 0
    #         score_sum = 0.0
            
    #         for key, obj in self.trajectory.items():
    #             if obj.score is not None:
    #                 detected_cnt += 1
    #                 score_sum += obj.score
                
    #             # 누락 프레임 채우기 (Interpolation with Prediction)
    #             if self.first_updated_timestamp <= key <= self.last_updated_timestamp:
    #                 if obj.updated_state is None:
    #                     obj.updated_state = obj.predicted_state
            
    #         avg_score = score_sum / (detected_cnt + 1e-5)
    #         for obj in self.trajectory.values():
    #             obj.score = avg_score

    #     # 2. Sliding Window 방식 (latency >= 0): 실시간 처리
    #     else:
    #         keys = sorted(list(self.trajectory.keys()))
    #         for key in keys:
    #             min_k = int(key - wind_size)
    #             max_k = int(key + wind_size)
                
    #             detected_cnt = 0
    #             score_sum = 0.0
                
    #             for k in range(min_k, max_k):
    #                 if k not in self.trajectory: continue
    #                 obj = self.trajectory[k]
    #                 if obj.score is not None:
    #                     detected_cnt += 1
    #                     score_sum += obj.score
                    
    #                 # 윈도우 내 누락 프레임 채우기
    #                 if self.first_updated_timestamp <= k <= self.last_updated_timestamp:
    #                      if obj.updated_state is None:
    #                          obj.updated_state = obj.predicted_state
                
    #             if wind_size != 0:
    #                 avg_score = score_sum / (detected_cnt + 1e-5)
    #                 self.trajectory[key].score = avg_score