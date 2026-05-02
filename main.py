import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import get_config, update_config
from scripts.train import SRGANTrainer
from scripts.test import SRGANTester


def train(args):
    config = get_config(args.config)
    
    updates = {}
    if args.resume:
        updates['checkpoint'] = {'resume': True, 'resume_path': args.resume}
    if args.epochs:
        updates['training'] = {'num_epochs': args.epochs}
    if args.batch_size:
        if 'training' not in updates:
            updates['training'] = {}
        updates['training']['batch_size'] = args.batch_size
    if args.lr:
        if 'training' not in updates:
            updates['training'] = {}
        updates['training']['learning_rate'] = args.lr
    
    if updates:
        config = update_config(config, updates)
    
    trainer = SRGANTrainer(config)
    trainer.train()


def test(args):
    config = get_config(args.config)
    
    tester = SRGANTester(
        config=config,
        checkpoint_path=args.checkpoint,
        device=args.device
    )
    
    if args.image_path:
        tester.test_single_image(
            image_path=args.image_path,
            save_path=args.save_path
        )
    else:
        tester.test()


def main():
    parser = argparse.ArgumentParser(
        description='SRGAN for Face Super-Resolution',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Train SRGAN
  python main.py train --config config/config.yaml
  
  # Train with custom parameters
  python main.py train --config config/config.yaml --epochs 100 --batch_size 16 --lr 1e-4
  
  # Resume training from checkpoint
  python main.py train --config config/config.yaml --resume checkpoints/latest_model.pth
  
  # Test on entire dataset
  python main.py test --config config/config.yaml --checkpoint checkpoints/best_model.pth
  
  # Test on single image
  python main.py test --config config/config.yaml --checkpoint checkpoints/best_model.pth --image_path test.jpg --save_path result.png
        '''
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    train_parser = subparsers.add_parser('train', help='Train SRGAN model')
    train_parser.add_argument('--config', type=str, default=None, help='Path to config file')
    train_parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    train_parser.add_argument('--epochs', type=int, default=None, help='Number of epochs')
    train_parser.add_argument('--batch_size', type=int, default=None, help='Batch size')
    train_parser.add_argument('--lr', type=float, default=None, help='Learning rate')
    
    test_parser = subparsers.add_parser('test', help='Test SRGAN model')
    test_parser.add_argument('--config', type=str, default=None, help='Path to config file')
    test_parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    test_parser.add_argument('--image_path', type=str, default=None, help='Path to single image for testing')
    test_parser.add_argument('--save_path', type=str, default=None, help='Path to save result image')
    test_parser.add_argument('--device', type=str, default=None, help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train(args)
    elif args.command == 'test':
        test(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
