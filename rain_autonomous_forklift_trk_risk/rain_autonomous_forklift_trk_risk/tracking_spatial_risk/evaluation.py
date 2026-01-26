import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

class EvaluationTracker:
    """특정 그리드 셀의 위험도(확률)를 시간(프레임)에 따라 추적하여 그래프 생성"""
    def __init__(self, cell_coords_dict, grid_shape):
        self.grid_height, self.grid_width = grid_shape
        
        self.cell_coords = {}
        for name, (r, c) in cell_coords_dict.items():
            if 0 <= r < self.grid_height and 0 <= c < self.grid_width:
                self.cell_coords[name] = (r, c)
            else:
                print(f"[WARN] [EvaluationTracker]: Cell '{name}' 좌표 ({r},{c}) 범위 초과. 건너뜁니다.")
        
        self.history = {'frame': []}
        for name in self.cell_coords:
            self.history[f'{name}_risk'] = [] 
            self.history[f'{name}_case'] = []

        print(f"[INFO] [EvaluationTracker]: 초기화 완료. Tracking {len(self.cell_coords)} cells.")

    def update(self, frame_id, prob_grid, case1_mask, case2_mask, case3_mask):
        """매 프레임 호출되어 위험도 추적 데이터(그래프용) 업데이트"""
        
        self.history['frame'].append(frame_id)
        
        for name, (r, c) in self.cell_coords.items():
            risk = prob_grid[r, c]
            case = 0
            
            # Frame 0일 때 초기값 0.5로 설정
            if frame_id == 0:
                self.history[f'{name}_risk'].append(0.5) 
                self.history[f'{name}_case'].append(0)
            else:
                if case1_mask[r, c]: case = 1
                elif case2_mask[r, c]: case = 2
                elif case3_mask[r, c]: case = 3
                
                self.history[f'{name}_risk'].append(risk)
                self.history[f'{name}_case'].append(case)

        # 콘솔에 간단한 진행 상황 출력
        if frame_id % 30 == 0:
            print(f"[EVALUATION] Frame {frame_id} processed.")
            
    def save_plot(self, output_dir="."):
        """노드 종료 시 호출되며, 추적된 대표 셀들의 위험도 변화를 그래프 파일로 저장"""
        
        if not self.history['frame']:
            print("[WARN] [EvaluationTracker]: 데이터가 수집되지 않았습니다. 그래프 생성을 건너뜁니다.")
            return

        frames = self.history['frame']
        
        try:
            plt.figure(figsize=(12, 7))
            for name in self.cell_coords:
                risk_data = self.history[f'{name}_risk']
                (r, c) = self.cell_coords[name]
                plt.plot(frames, risk_data, label=f'Cell {name}', linewidth=2)
            
            plt.xlabel('Time (Frame ID)', fontsize=14)
            plt.ylabel('Risk Probability', fontsize=14)
            plt.title('Risk Over Time', fontsize=16)
            plt.ylim(-0.05, 1.05) # Y축 고정
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.legend(fontsize=12)
            plt.tight_layout()
            
            combined_filename = os.path.join(output_dir, "risk_plot_combined.png")
            plt.savefig(combined_filename)
            print(f"[INFO] [EvaluationTracker]: 통합 그래프가 '{combined_filename}'에 저장되었습니다.")
            plt.close()
            
        except Exception as e:
            print(f"[ERROR] [EvaluationTracker]: 통합 그래프 저장 실패: {e}")