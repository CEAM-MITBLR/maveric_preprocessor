import torch
import numpy as np
from PIL import Image
from model.OneRestore import OneRestore
from model.Embedder import Embedder
from utils.utils import load_embedder_ckpt

# Load models
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
embedder = load_embedder_ckpt(device, freeze_model=True, ckpt_name="./ckpts/embedder_best_clean.tar")

# Load your trained model (replace epoch number)
model_path = "./ckpts/OneRestore_model_20_XX.XX_XX.XX_XX.XX_XX.XX.tar"
checkpoint = torch.load(model_path)
restorer = OneRestore().to(device)
restorer.load_state_dict(checkpoint['state_dict'])
restorer.eval()

# Test on an image
img = Image.open("./image/CDD-11_test/haze/test_image.png")
img_tensor = torch.Tensor(np.array(img)/255).transpose(0, 2).unsqueeze(0).to(device)

with torch.no_grad():
    text_embedding, _, _ = embedder(["haze"], 'text_encoder')
    output = restorer(img_tensor, text_embedding)

# Save result
from torchvision.utils import save_image
save_image(output, "restored_result.png", value_range=(0, 1))
print("Result saved as restored_result.png")