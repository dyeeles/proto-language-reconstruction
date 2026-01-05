#!/bin/bash

# Latin Reconstruction Neural Network - Run Script
# This script handles installation and runs the project

set -e  # Exit on error

echo "======================================================================="
echo "LATIN RECONSTRUCTION NEURAL NETWORK PROJECT"
echo "======================================================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if we're in the right directory
if [ ! -f "main.py" ]; then
    print_error "Please run this script from the latin_reconstruction directory"
    exit 1
fi

# Parse command line arguments
MODE="demo"
INSTALL="ask"

show_help() {
    echo "Usage: ./run.sh [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --demo          Run demo mode (no training, default)"
    echo "  --train         Run full training (requires PyTorch)"
    echo "  --install       Install dependencies before running"
    echo "  --no-install    Skip dependency installation"
    echo "  --help          Show this help message"
    echo ""
    echo "Examples:"
    echo "  ./run.sh                    # Run demo (no installation)"
    echo "  ./run.sh --train            # Run training (asks about installation)"
    echo "  ./run.sh --demo --install   # Install dependencies then run demo"
    echo "  ./run.sh --train --install  # Install dependencies then train"
    echo ""
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --demo)
            MODE="demo"
            shift
            ;;
        --train)
            MODE="train"
            shift
            ;;
        --install)
            INSTALL="yes"
            shift
            ;;
        --no-install)
            INSTALL="no"
            shift
            ;;
        --help|-h)
            show_help
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            show_help
            exit 1
            ;;
    esac
done

# Function to check if a Python package is installed
check_package() {
    python3 -c "import $1" 2>/dev/null
    return $?
}

# Check Python version
print_info "Checking Python version..."
PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
print_success "Python $PYTHON_VERSION detected"

# Check dependencies for training mode
if [ "$MODE" = "train" ]; then
    print_info "Training mode requires: torch, numpy, pandas, matplotlib, scikit-learn, tqdm"
    
    MISSING_DEPS=()
    
    if ! check_package torch; then
        MISSING_DEPS+=("torch")
    fi
    if ! check_package numpy; then
        MISSING_DEPS+=("numpy")
    fi
    if ! check_package pandas; then
        MISSING_DEPS+=("pandas")
    fi
    if ! check_package matplotlib; then
        MISSING_DEPS+=("matplotlib")
    fi
    if ! check_package sklearn; then
        MISSING_DEPS+=("scikit-learn")
    fi
    if ! check_package tqdm; then
        MISSING_DEPS+=("tqdm")
    fi
    
    if [ ${#MISSING_DEPS[@]} -gt 0 ]; then
        print_warning "Missing dependencies: ${MISSING_DEPS[*]}"
        
        if [ "$INSTALL" = "ask" ]; then
            echo ""
            echo -n "Would you like to install missing dependencies? [y/N] "
            read -r response
            if [[ "$response" =~ ^[Yy]$ ]]; then
                INSTALL="yes"
            else
                INSTALL="no"
            fi
        fi
        
        if [ "$INSTALL" = "yes" ]; then
            print_info "Installing dependencies..."
            echo ""
            
            # Fix numpy/pandas compatibility first
            print_info "Fixing numpy/pandas compatibility..."
            pip uninstall -y numpy pandas 2>/dev/null || true
            pip install --no-cache-dir "numpy<2.0" "pandas>=2.0" || {
                print_error "Failed to install numpy/pandas"
                exit 1
            }
            
            # Install other packages
            print_info "Installing other packages from requirements.txt..."
            pip install -r requirements.txt || {
                print_error "Installation failed!"
                echo ""
                print_info "Try running manually:"
                echo "  pip install torch numpy pandas matplotlib scikit-learn tqdm"
                exit 1
            }
            
            print_success "Dependencies installed successfully!"
            echo ""
        else
            print_error "Cannot run training without dependencies!"
            echo ""
            print_info "Please install manually:"
            echo "  pip install torch numpy pandas matplotlib scikit-learn tqdm"
            echo ""
            print_info "Or run: ./run.sh --train --install"
            exit 1
        fi
    else
        print_success "All dependencies already installed!"
    fi
fi

# Run the appropriate mode
echo ""
echo "======================================================================="
if [ "$MODE" = "demo" ]; then
    echo "RUNNING DEMO MODE"
    echo "======================================================================="
    echo ""
    print_info "This will demonstrate the project without training"
    print_info "Demo shows data processing, architecture, and examples"
    echo ""
    
    python3 demo.py
    
    echo ""
    echo "======================================================================="
    print_success "Demo completed!"
    echo "======================================================================="
    echo ""
    print_info "To train the model, run: ./run.sh --train"
    
else
    echo "RUNNING TRAINING MODE"
    echo "======================================================================="
    echo ""
    print_warning "Training will take 10-30 minutes depending on your hardware"
    print_info "Training on 41 cognate sets with 70/15/15 train/val/test split"
    echo ""
    echo -n "Continue? [Y/n] "
    read -r response
    if [[ "$response" =~ ^[Nn]$ ]]; then
        print_info "Training cancelled"
        exit 0
    fi
    
    echo ""
    print_info "Starting training..."
    echo ""
    
    python3 main.py
    
    echo ""
    echo "======================================================================="
    print_success "Training completed!"
    echo "======================================================================="
    echo ""
    print_info "Results saved to:"
    echo "  • checkpoints/best_model.pt       - Best trained model"
    echo "  • checkpoints/vocab.json          - Phoneme vocabulary"
    echo "  • results/training_curves.png     - Loss and accuracy plots"
    echo "  • results/test_results.json       - Evaluation metrics"
    echo ""
fi

echo "======================================================================="
print_info "Project files:"
echo "  • README.md              - Full documentation"
echo "  • PROJECT_SUMMARY.md     - Quick overview"
echo "  • demo.py                - Run demonstrations"
echo "  • main.py                - Training script"
echo "======================================================================="
