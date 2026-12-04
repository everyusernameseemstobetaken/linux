import numpy as np
from ldm_limix import LimiXPredictor

# Sample synthetic data
rng = np.random.default_rng(42)
X_train = rng.standard_normal((200, 10))
y_train = (X_train[:, 0] + X_train[:, 1] > 0).astype(int)
X_test = rng.standard_normal((50, 10))

# Initialize LimiX-2 on GPU (update path if find showed a different subfolder)
predictor = LimiXPredictor(
    model_path="./models/LimiX-2.ckpt",
    device="cuda"
)

# Run zero-shot prediction
preds = predictor.predict(X_train, y_train, X_test)
print("Predictions:", preds[:10])
