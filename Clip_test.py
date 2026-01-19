import torch # PyTorch library for deep learning
import clip # OpenAI's CLIP model
import numpy as np # Numerical computing library, for cosine similarity calculation
from PIL import Image # Library for image processing

# Load CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# Function to get image embedding vector
def get_image_embedding(image_path):
    image = preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device) # Open image and convert to RGB
    with torch.no_grad():
        embedding = model.encode_image(image) # encoding image into a feature vector 
    embedding = embedding / embedding.norm(dim=-1, keepdim=True)  # Normalize the embedding
    return embedding.cpu().numpy()[0]

# Function to calculate cosine similarity between two vectors
def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

# Image paths
img1_path = "E:\\ACS\\3S\\Clip test\\reference_pic.jpg"
img2_path = "E:\\ACS\\3S\\Clip test\\Screenshot 2026-01-18 204524.png"

# Calculate embeddings vectors
vec1 = get_image_embedding(img1_path)
vec2 = get_image_embedding(img2_path)

# Calculate cosine similarity
similarity = cosine_similarity(vec1, vec2) 
similarity_percent = similarity * 100
print("Cosine similarity:", similarity)
print("Similarity percentage:", similarity_percent)
