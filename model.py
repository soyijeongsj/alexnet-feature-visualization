import numpy as np
import torch

from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.models import alexnet, AlexNet_Weights

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(4)

# ReLu positions in AlexNet's feature layers
# We measure the response AFTER ReLu and BEFORE max pooling
layer_positions = {"conv1": 1, "conv2": 4, "conv3": 7, "conv4": 9, "conv5": 11}
channel_counts = {"conv1": 64, "conv2": 192, "conv3": 384, "conv4": 256, "conv5": 256}

weights = AlexNet_Weights.IMAGENET1K_V1
preprocess = weights.transforms()
crop_image = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])

# Loading pretrained AlexNet
def load_model():
	# Only keep convolutional features, we do not need classifier
	model = alexnet(weights=weights).features.to(device)
	model.eval()

	# Freeze the learned weights, only input image will be optimized
	for parameter in model.parameters():
		parameter.requires_grad = False

	return model

# Getting activation maps from one layer
def get_activation(model, images, layer_name, before_relu=False) :
	saved_activation = []

	# A forward hook saves a layer's output when that layer runs
	def save_activation(layer, inputs, output) :
		saved_activation.append(output)

	position = layer_positions[layer_name]

	if before_relu :
		position -= 1
	   
	hook = model[position].register_forward_hook(save_activation)

	# Run as far as the selected layer, then remove temp hook
	try:
		model[:position + 1](images)
	finally:
		hook.remove()

	return saved_activation[0]

# Preparing and analyzing a normal image
def open_image(path) :
	with Image.open(path) as image :
		return ImageOps.exif_transpose(image).convert("RGB")
	
def analyze_image(model, image, layer_name, channel) :
	image_tensor = preprocess(image).unsqueeze(0).to(device)

	with torch.no_grad() :
		activations = get_activation(model, image_tensor, layer_name)
		activation_map = activations[0, channel]
		score = activation_map.mean().item()

	return activation_map.cpu().numpy(), score

# Normalizing the image that we are optimizing
def normalize_image(image) :
	mean = image.new_tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
	std = image.new_tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
	return (image - mean) / std

# Optimizing pixels to increase one channel's activation

def optimize_image(model, layer_name, channel, seed = 0, num_steps=128) :
	if num_steps < 1 :
		raise ValueError("num_steps must be at least 1.")
	
	torch.manual_seed(seed)

	# Start with random noise, Shape: batch, RGB channels, height, width
	image = 0.5 + 0.1 * torch.randn(1, 3, 224, 224)
	image = image.clamp(0, 1).to(device)
	image.requires_grad = True

	# Optimizer updates image PIXELS not model.parameters()
	optimizer = torch.optim.Adam([image], lr = 0.05)
	activation_scores = []

	for step in range(num_steps) :
		optimizer.zero_grad()

		# Forward pass and channel score
		activations = get_activation(model, normalize_image(image), layer_name)
		score = activations[0, channel].mean()

		# Total variation discourages large differences between neighboring pixels
		vertical_difference = (image[:, :, 1:, :] - image[:, :, :-1, :]).abs().mean()
		horizontal_difference = (image[:, :, :, 1:] - image[:, :, :, :-1]).abs().mean()
		total_variation = vertical_difference + horizontal_difference

		# Pixel magnitude discourages large pixel values
		pixel_magnitude = (image ** 2).mean()

		# Minimize negative activation, plus the two penalties
		optimization_score = score

		# Give inactive channels a gradient to get started.
		if score.item() == 0:
			before_relu = get_activation(
				model, normalize_image(image), layer_name, before_relu=True)
			optimization_score = before_relu[0, channel].mean()
		
		loss = -optimization_score + 0.1 * total_variation + 0.001 * pixel_magnitude
		activation_scores.append(score.item())

		# Backwards pass and pixel update
		loss.backward()
		optimizer.step()

		# Keep RGB values between 0 and 1
		with torch.no_grad() :
			image.clamp_(0, 1)

	# Measure again AFTER final update
	with torch.no_grad() :
		activations = get_activation(model, normalize_image(image), layer_name)
		final_score = activations[0, channel].mean().item()
		activation_scores.append(final_score)

	return image.detach().cpu(), activation_scores

# Converting results into display images
def tensor_to_image(image_tensor) :
	pixels = image_tensor[0].permute(1, 2, 0).numpy()
	pixels = np.round(pixels.clip(0, 1) * 255).astype(np.uint8)
	return Image.fromarray(pixels)

def make_overlay(image, activation_map) :
	import matplotlib.pyplot as plt

	# Scale each map seperately for display, this doesn't change its score
	lowest = activation_map.min()
	highest = activation_map.max()
	scaled_map = np.zeros_like(activation_map)
	if highest > lowest :
		scaled_map = (activation_map - lowest) / (highest - lowest)
	
	heatmap = Image.fromarray(np.round(scaled_map * 255).astype(np.uint8))
	heatmap = heatmap.resize(image.size, Image.Resampling.BILINEAR)
	colors = plt.get_cmap("inferno")(np.array(heatmap) / 255)[:, :, :3] 
	overlay = 0.55 * np.array(image) / 255 + 0.45 * colors
	return Image.fromarray(np.round(overlay * 255).astype(np.uint8))