class Object:
    def __init__(self):
        self.updated_state=None # state after update
        self.predicted_state=None # state after prediction
        self.detected_state=None # state from detection
        self.updated_covariance=None # covariance after update
        self.predicted_covariance=None # covariance after prediction
        self.prediction_score=None # prediction score
        self.score=None # detection score
        self.features=None # feature vector