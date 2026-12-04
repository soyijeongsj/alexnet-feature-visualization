import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision

from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder, Imagenette
from model import load_model, get_activation, optimize_image, analyze_image
from model import device, preprocess, crop_image, open_image, tensor_to_image, make_overlay

# Project Settings
data_folder = Path("data")
results_folder = Path("results")
images_per_class = 50
sample_seed = 42
num_steps = 128
random_seeds = [0, 1, 2]

selected_channels = {
	"conv1": [0, 16, 32],
	"conv2": [0, 48, 96],
	"conv3": [0, 96, 192],
	"conv4": [0, 64, 128],
	"conv5": [0, 64, 128]
}

class_names = {
    "n01440764": "tench", "n02102040": "English springer",
    "n02979186": "cassette player", "n03000684": "chain saw",
    "n03028079": "church", "n03394916": "French horn",
    "n03417042": "garbage truck", "n03425413": "gas pump",
    "n03445777": "golf ball", "n03888257": "parachute"
}

# Running the experiment 
def main() :
	if results_folder.exists() and any(results_folder.iterdir()) :
		raise ValueError("The results folder already has files. Change results_folder above for a new run.")
	
	# Make repeated runs reproducible on the same software and hardware.
	torch.manual_seed(42)
	torch.use_deterministic_algorithms(True)
	torch.backends.cudnn.benchmark = False

	# Download Imagenette if not already available
	data_folder.mkdir(exist_ok = True, parents = True)
	validation_folder = data_folder / "imagenette2-320" / "val"
	if not validation_folder.exists() :
		Imagenette(root = str(data_folder), split = "val", size = "320px", download = True)
	
	dataset = ImageFolder(str(validation_folder), transform = preprocess, loader = open_image)
	if set(dataset.classes) != set(class_names) :
		raise ValueError("Expected the ten Imagenette validation class folders.")
	
	# Choose 50 images from each class: 500 images total
	random_generator = random.Random(sample_seed)
	selected_indices = []
	for class_number in range(len(dataset.classes)) :
		class_indices = []
		for index, (path, label) in enumerate(dataset.samples) :
			if label == class_number :
				class_indices.append(index)

		chosen_indices = random_generator.sample(class_indices, images_per_class)
		selected_indices.extend(sorted(chosen_indices))

	sample = Subset(dataset, selected_indices)
	dataloader = DataLoader(sample, batch_size = 16, shuffle = False)
	model = load_model()
	results_folder.mkdir(parents=True, exist_ok=True)

	# Save exactly which images and settings were used
	sample_paths = []
	for index in selected_indices :
		path, label = dataset.samples[index]
		sample_paths.append({"path": str(Path(path).relative_to(validation_folder)),
				   "class_name": class_names[dataset.classes[label]]})
	pd.DataFrame(sample_paths).to_csv(results_folder / "sample.csv", index = False)
	settings = {"status": "running", "weights": "IMAGENET1K_V1", "sample_seed": sample_seed, "images_per_class": images_per_class,
		"channels": selected_channels, "learning_rate": 0.05, "tv_weight": 0.1, "l2_weight": 0.001, "device": str(device), "torch": torch.__version__,
		"torchvision": torchvision.__version__}
	with open(results_folder / "settings.json", "w") as file :
		json.dump(settings, file, indent = 2)

	all_results = []
	summary_results = []
	all_image_scores = []

	for layer_name, channels in selected_channels.items() :
		print(f"Getting activations for {layer_name}...", flush = True)

		# Calculates every sampled image's mean activation in this layer
		image_scores = []
		with torch.no_grad() :
			for images, labels in dataloader :
				activations = get_activation(model, images.to(device), layer_name)
				scores = activations.mean(dim=(2, 3))
				image_scores.append(scores.cpu())
		image_scores = torch.cat(image_scores)

		for channel in channels :
			folder = results_folder / f"{layer_name}_{channel}"
			folder.mkdir()
			print(f"Analyizing {layer_name}, channel {channel}...", flush = True)

			for index, row in enumerate(sample_paths) :
				all_image_scores.append({"layer": layer_name, "channel": channel, 
					   "path": row["path"], "score": image_scores[index, channel].item()})
				
			# Get the five images with highest mean activation
			top_indices = torch.argsort(image_scores[:, channel], descending = True, stable = True)[:5]
			top_images = []
			for rank, sample_index in enumerate(top_indices, start = 1) :
				sample_index = sample_index.item()
				dataset_index = selected_indices[sample_index]
				path, label = dataset.samples[dataset_index]
				image = open_image(path)
				activation_map, score = analyze_image(model, image, layer_name, channel)
				cropped_image = crop_image(image)
				cropped_image.save(folder / f"top_{rank}.png")
				make_overlay(cropped_image, activation_map).save(folder / f"overlay_{rank}.png")
				top_images.append({"rank": rank, "class_name": class_names[dataset.classes[label]],
								"path": sample_paths[sample_index]["path"], "score": score})
			pd.DataFrame(top_images).to_csv(folder / "top_images.csv", index = False)

			# Optimize the selected channel from three random starting images
			before_scores = []
			after_scores = []
			plt.figure(figsize = (6, 4))
			for seed in random_seeds :
				optimized_image, scores = optimize_image(model, layer_name, channel, seed, num_steps)
				tensor_to_image(optimized_image).save(folder / f"optimized_seed_{seed}.png")
				pd.DataFrame({"step": range(len(scores)), "activation": scores}).to_csv(
					folder / f"history_seed{seed}.csv", index = False)
				plt.plot(scores, label = f"Seed {seed}")
				before_scores.append(scores[0])
				after_scores.append(scores[-1])
				all_results.append({"layer": layer_name, "channel": channel, "seed": seed,
				    "before": scores[0], "after": scores[-1], "gain": scores[-1] - scores[0]})
			
			plt.xlabel("Optimization Step")
			plt.ylabel("Mean Channel Activation")
			plt.legend()
			plt.tight_layout()
			plt.savefig(folder / "activation_curve.png")
			plt.close()
			summary_results.append({"channel": f"{layer_name}:{channel}", "before": np.mean(before_scores),
					  "after": np.mean(after_scores), "std": np.std(after_scores, ddof = 1)})
			pd.DataFrame(all_results).to_csv(results_folder / "metrics.csv", index = False)

	# Saving evaluation results and comparing before/after activation
	summary = pd.DataFrame(summary_results)
	summary.to_csv(results_folder / "summary.csv", index=False)
	pd.DataFrame(all_image_scores).to_csv(results_folder / "image_scores.csv", index=False)
	positions = np.arange(len(summary))
	plt.figure(figsize=(11, 5))
	plt.bar(positions - 0.2, summary["before"], width=0.4, label="Before")
	plt.bar(positions + 0.2, summary["after"], width=0.4, yerr=summary["std"], label="After (mean +/- SD)")
	plt.xticks(positions, summary["channel"], rotation=45, ha="right")
	plt.ylabel("Mean channel activation")
	plt.title("Before and after optimization -- compare within each channel")
	plt.legend()
	plt.tight_layout()
	plt.savefig(results_folder / "evaluation.png")
	plt.close()

	settings["status"] = "complete"
	with open(results_folder / "settings.json", "w") as file:
		json.dump(settings, file, indent=2)
	results = pd.DataFrame(all_results)
	print("\nFinal Results")
	print(results.to_string(index=False))
	print(f"\nActivation increased in {(results['gain'] > 0).sum()} of {len(results)} runs.")

if __name__ == "__main__":
	main()