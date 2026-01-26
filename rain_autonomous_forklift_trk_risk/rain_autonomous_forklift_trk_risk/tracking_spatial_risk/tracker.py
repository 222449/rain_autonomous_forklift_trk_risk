import numpy as np
from scipy.optimize import linear_sum_assignment
from .trajectory import Trajectory
from .box_op import convert_bbs_type, register_bbs

"""Tracking-by-detection 방식: 예측 - Cost 계산 - Association - Update & 생성"""
class Tracker3D:
    def __init__(self, config):
        """
        3D Tracker 객체 초기화
        """
        self.config = config
        self.tracking_features = config.tracker['tracking_features']
        self.bb_as_features = config.tracker['bb_as_features']
        self.box_type = config.tracker['box_type']
        
        # 현재 프레임 데이터를 저장할 변수들
        self.current_timestamp = None # 현재 프레임 타임스탬프
        self.current_pose = None # 현재 프레임 Pose 행렬
        self.current_bbs = None # 현재 프레임 Bbox 배열
        self.current_features = None # 현재 프레임 특징 벡터
        self.current_scores = None # 현재 프레임 점수
        
        self.label_seed = 0 # 객체 ID 생성 시드
        self.active_trajectories = {} # 현재 추적 중인 객체 {ID: Trajectory}
        self.dead_trajectories = {}   # 추적 종료된 객체

    def tracking(self, bbs_3D, features=None, scores=None, pose=None, timestamp=None):
        """
        주어진 timestamp에서 객체 추적 수행
        Returns:
            bbs: 추적 결과 ID 부여된 Bbox 배열
            ids: 각 Bbox에 할당된 ID
        """
        self.current_bbs = bbs_3D
        self.current_features = features
        self.current_scores = scores
        self.current_pose = pose
        self.current_timestamp = timestamp

        # 현재 추적 중인 객체들의 미래 상태 예측 (Predict Step)
        self.trajectories_prediction()

        if self.current_bbs is None or len(self.current_bbs) == 0:
            return np.empty((0, 7)), np.empty((0,), dtype=int)

        # 데이터 포맷 통일 및 좌표계 변환
        self.current_bbs = convert_bbs_type(self.current_bbs, self.box_type) # Box 포맷 변환
        self.current_bbs = register_bbs(self.current_bbs, self.current_pose) # Global 좌표계로 변환
        
        # 데이터 연관 (Data Association) - 탐지된 객체와 예측된 궤적 매칭
        ids = self.association()
        
        # 매칭 결과를 바탕으로 Update 및 신규 궤적 생성
        bbs, ids = self.trajectories_update_init(ids)
        return bbs, ids

    def trajectories_prediction(self):
        """
        이전 프레임까지 추적하던 객체들이 현재 어디 있을지 예측.
        오래 탐지되지 않은 객체는 dead_trajectories로 이동.
        """
        if not self.active_trajectories:
            return

        dead_track_ids = [] # 삭제 대상 리스트 생성
        max_pred = self.config.thresholds['max_prediction_num'] # 최대 예측 허용 횟수
        max_pred_new = self.config.thresholds['max_prediction_num_for_new_object'] # 신규 객체에 대한 최대 예측 허용 횟수

        for key, tra in self.active_trajectories.items():
            # 삭제 조건 1: max_prediction_num 이상 연속으로 감지 안 됨
            if tra.consecutive_missed_num >= max_pred:
                dead_track_ids.append(key) # 삭제 대상 리스트에 추가
                continue
            
            # 삭제 조건 2: 새로 생성됐는데(1번 탐지) 이후 계속 예측만 됨 (오탐지 가능성)
            life_len = len(tra)
            missed = tra.consecutive_missed_num
            if (life_len - missed == 1) and (life_len >= max_pred_new):
                dead_track_ids.append(key)
                continue

            # 궤적 상태 예측 수행
            tra.state_prediction(self.current_timestamp)

        # Dead 궤적 정리
        for id in dead_track_ids:
            self.dead_trajectories[id] = self.active_trajectories.pop(id)

    def compute_cost_map(self):
        """
        현재 감지된 객체(Detections)와 예측된 궤적(Predictions) 사이의 Cost Matrix 계산
        Returns:
            cost_matrix: (N, M) - 행: 탐지, 열: 예측
            all_ids: 활성 궤적 ID 리스트
        """
        all_ids = list(self.active_trajectories.keys())
        
        # 1. Predictions 구성 (M개)
        preds_list = []
        for key in all_ids: # 각 활성 궤적에 대해
            track = self.active_trajectories[key]
            curr_pred = track.trajectory[self.current_timestamp]
            
            # State(13) + Prediction Score(1) -> (14,)
            state = curr_pred.predicted_state.reshape(-1)
            score = np.array([curr_pred.prediction_score])
            preds_list.append(np.concatenate([state, score]))

        # 2. Detections 구성 (N개)
        dets_list = []
        for i in range(len(self.current_bbs)):
            box = self.current_bbs[i]
            features = self.current_features[i] if self.current_features is not None else None
            score = self.current_scores[i]
            
            # 탐지된 객체의 초기 상태 벡터를 얻기 위해 임시 Trajectory 객체 생성
            temp_tra = Trajectory(init_bb=box, init_features=features, init_score=score,
                                  init_timestamp=self.current_timestamp, label=1,
                                  tracking_features=self.tracking_features,
                                  bb_as_features=self.bb_as_features,
                                  config=self.config)
            
            state = temp_tra.trajectory[self.current_timestamp].predicted_state.reshape(-1) # 탐지된 객체의 상태를 초기 상태 벡터로 사용
            dets_list.append(state)

        all_dets = np.array(dets_list)   # Shape: (N, 13)
        all_preds = np.array(preds_list) # Shape: (M, 14)

        # 브로드캐스팅을 위한 차원 확장 및 거리 계산
        # Dets: (N, 1, 3), Preds: (1, M, 3) - XYZ 좌표만 사용
        dets_broad = all_dets[:, np.newaxis, :3] 
        preds_broad = all_preds[np.newaxis, :, :3] 
        
        # 유클리드 거리 계산 (N, M)
        # sum((x1-x2)^2)
        dist = np.sum((dets_broad - preds_broad) ** 2, axis=2) 
        dist = np.sqrt(dist)
        
        # Cost = Distance / Prediction Score
        # 신뢰도가 높을수록(분모가 클수록) Cost가 낮아져 매칭 확률 증가
        epsilon = 1e-6
        pred_scores = all_preds[np.newaxis, :, -1] # (1, M)
        cost_matrix = dist / (pred_scores + epsilon)
        
        return cost_matrix, all_ids

    def association(self):
        """
        헝가리안 알고리즘을 사용하여 탐지된 객체들과 예측된 궤적들 간의 데이터 연관 수행
        """
        if not self.active_trajectories:
            # 활성 궤적이 없으면 모든 탐지를 새로운 객체로 할당
            ids = [self.label_seed + i for i in range(len(self.current_bbs))] # 현재 프레임의 감지된 객체들에 대해
            self.label_seed += len(self.current_bbs)
            return ids

        cost_map, all_ids = self.compute_cost_map() # cost matrix와 활성 궤적 ID들 계산
        
        # 헝가리안 알고리즘으로 최적 매칭 인덱스 계산
        # row_ind: detection 인덱스, col_ind: prediction 인덱스
        row_ind, col_ind = linear_sum_assignment(cost_map)
        
        ids = [-1] * len(self.current_bbs) # -1(새 객체)로 초기화
        
        # 매칭 결과 처리 (임계값 적용)
        for r, c in zip(row_ind, col_ind):
            if cost_map[r, c] < 2.0: # Cost 임계값
                ids[r] = all_ids[c] # 매칭된 ID 할당
        
        # 매칭되지 않은 객체(ids가 -1)에 새로운 ID 부여
        for i in range(len(ids)):
            if ids[i] == -1:
                ids[i] = self.label_seed # 새로운 ID 부여
                self.label_seed += 1
                
        return ids

    def trajectories_update_init(self, ids):
        """
        데이터 연관 결과를 바탕으로 기존 궤적 업데이트 또는 신규 궤적 생성
        """
        valid_bbs = [] # 유효한 Bbox들을 저장할 리스트
        valid_ids = [] # 유효한 ID들을 저장할 리스트
        
        update_score_threshold = self.config.thresholds['update_score']
        init_score_threshold = self.config.thresholds['init_score']

        for i, label in enumerate(ids):
            box = self.current_bbs[i]
            score = self.current_scores[i]
            features = self.current_features[i] if self.current_features is not None else None

            # Case 1: 기존 ID 매칭 & 점수가 업데이트 임계값 초과
            if label in self.active_trajectories and score > update_score_threshold:
                self.active_trajectories[label].state_update(
                    bb=box, features=features, score=score, timestamp=self.current_timestamp
                )
                valid_bbs.append(box)
                valid_ids.append(label)
            
            # Case 2: 새로운 ID (매칭 실패) & 점수가 초기화 임계값 초과
            elif score > init_score_threshold:
                new_tra = Trajectory(init_bb=box, init_features=features, init_score=score,
                                     init_timestamp=self.current_timestamp, label=label,
                                     tracking_features=self.tracking_features,
                                     bb_as_features=self.bb_as_features,
                                     config=self.config)
                self.active_trajectories[label] = new_tra
                valid_bbs.append(box)
                valid_ids.append(label)
            
            # Case 3: 점수가 너무 낮으면 무시 (Noise Filtering)
            else:
                continue
            
        return np.array(valid_bbs), np.array(valid_ids)

    # def post_processing(self, config):
    #     """전체 궤적에 대해 후처리(Smoothing) 수행"""
    #     tra = {} # 필터링 된 Trajectory들을 저장할 딕셔너리
        
    #     # 죽은 궤적들에 대해
    #     for key in self.dead_trajectories.keys():
    #         track = self.dead_trajectories[key]
    #         track.filtering(config)
    #         tra[key] = track
            
    #     # active 궤적들에 대해
    #     for key in self.active_trajectories.keys():
    #         track = self.active_trajectories[key]
    #         track.filtering(config)
    #         tra[key] = track
            
    #     return tra