import torch
import torch.nn as nn
from torchvision.utils import save_image
import os
import argparse


# =============================================================================
# IMPORTANT: Model Architecture
# You must paste the exact class definition for your PixelArtGenerator
# and the weights_init function here. PyTorch needs to know the model's
# architecture before it can load the saved weights into it.
# =============================================================================

def weights_init(m):
    """
    Custom weight initialization for GANs.
    """
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class PixelArtGenerator(nn.Module):
    """
    Conditional Generator optimized for pixel art.
    """

    def __init__(self, noise_dim=100, num_classes=5, class_embed_dim=50, channels=3, feature_maps=64):
        super().__init__()
        self.noise_dim = noise_dim
        self.class_embed_dim = class_embed_dim
        self.label_embedding = nn.Embedding(num_classes, class_embed_dim)
        input_dim = noise_dim + class_embed_dim
        self.project = nn.Sequential(
            nn.Linear(input_dim, feature_maps * 8 * 4 * 4),
            nn.ReLU(True)
        )
        self.main = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(feature_maps * 8, feature_maps * 4, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(feature_maps * 4),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(feature_maps * 4, feature_maps * 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(feature_maps * 2),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(feature_maps * 2, feature_maps, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(feature_maps),
            nn.ReLU(True),
            nn.Conv2d(feature_maps, channels, 3, 1, 1),
            nn.Tanh()
        )
        self.apply(weights_init)

    def forward(self, noise, labels):
        label_embed = self.label_embedding(labels)
        gen_input = torch.cat([noise, label_embed], dim=1)
        x = self.project(gen_input)
        x = x.view(x.size(0), -1, 4, 4)
        output = self.main(x)
        return output


def generate(args):
    """Main function to generate images from a checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    generator = PixelArtGenerator(
        noise_dim=args.noise_dim,
        num_classes=args.num_classes
    ).to(device)

    if not os.path.exists(args.checkpoint_path):
        print(f"Error: Checkpoint file not found at '{args.checkpoint_path}'")
        return

    print(f"Loading checkpoint from: {args.checkpoint_path}")
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    generator.load_state_dict(checkpoint['generator_state'])
    generator.eval()

    if args.seed is not None:
        print(f"Using random seed: {args.seed}")
        torch.manual_seed(args.seed)

    with torch.no_grad():
        if args.num_per_class is not None:
            print(
                f"Generating {args.num_per_class} images for each of the {args.num_classes} classes with variety level: {args.variety}")
            num_images = args.num_per_class * args.num_classes

            # Create an ordered list of labels: e.g., [0,0,0,0, 1,1,1,1, ...]
            class_labels = torch.arange(0, args.num_classes, device=device)
            labels = class_labels.repeat_interleave(args.num_per_class)
            args.nrow = args.num_classes

            # --- NEW: VARIETY GENERATION LOGIC ---
            # Generate a single "base" noise vector for each class
            base_noise_per_class = torch.randn(args.num_classes, args.noise_dim, device=device)
            # Repeat the base noise for each sample we want to generate in that class
            base_noise = base_noise_per_class.repeat_interleave(args.num_per_class, dim=0)
            # Create small, random variations and scale them by the --variety parameter
            variation_noise = torch.randn_like(base_noise) * args.variety
            # Add the variations to the base noise to get our final noise vectors
            final_noise = base_noise + variation_noise

        else:  # Logic for other generation modes (random or single class)
            if args.class_id is not None:
                num_images = args.num_images
                labels = torch.full((num_images,), args.class_id, dtype=torch.long, device=device)
            else:  # Default random generation
                num_images = args.num_images
                labels = torch.randint(0, args.num_classes, (num_images,), device=device)

            # For random or single-class generation, we just use standard random noise
            final_noise = torch.randn(num_images, args.noise_dim, device=device)

        generated_images = generator(final_noise, labels)
        generated_images = generated_images * 0.5 + 0.5

    output_path = os.path.join(args.output_dir, args.output_filename)
    save_image(generated_images, output_path, nrow=args.nrow, normalize=False)
    print(f"\nSuccessfully generated and saved art to: {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate Pixel Art from a trained GAN checkpoint.")

    parser.add_argument("--checkpoint_path", type=str, default="checkpoint_epoch_070.pt",
                        help="Path to the trained generator .pt checkpoint file.")
    parser.add_argument("--noise_dim", type=int, default=100, help="Dimension of the noise vector.")
    parser.add_argument("--num_classes", type=int, default=5, help="Number of classes the model was trained on.")
    parser.add_argument("--num_images", type=int, default=64, help="Number of images to generate.")
    parser.add_argument("--output_dir", type=str, default="final_art", help="Directory to save the generated images.")
    parser.add_argument("--output_filename", type=str, default="generated_sprites.png",
                        help="Filename for the output image grid.")
    parser.add_argument("--nrow", type=int, default=8, help="Number of images in each row of the grid.")
    parser.add_argument("--seed", type=int, default=None, help="Set a random seed for reproducible results.")

    # --- NEW: VARIETY ARGUMENT ---
    parser.add_argument("--variety", type=float, default=0.5,
                        help="Controls the amount of variation for --num_per_class mode. Higher is more varied. (e.g., 0.2 to 1.5)")

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--class_id", type=int, default=None, help="Generate images of only a specific class ID.")
    group.add_argument("--num_per_class", type=int, default=None,
                       help="Generate a specific number of images for each class.")

    args = parser.parse_args()
    generate(args)

