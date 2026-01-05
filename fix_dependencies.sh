#!/bin/bash

# Fix Dependencies Script
# Resolves numpy/pandas compatibility issues

echo "======================================================================="
echo "FIXING DEPENDENCIES"
echo "======================================================================="
echo ""

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${YELLOW}This script will fix the numpy/pandas compatibility issue.${NC}"
echo ""

# Uninstall problematic versions
echo "Step 1: Uninstalling old numpy and pandas..."
pip uninstall -y numpy pandas 2>/dev/null || true

# Install compatible versions
echo ""
echo "Step 2: Installing compatible versions..."
pip install --no-cache-dir "numpy<2.0" "pandas>=2.0"

# Verify installation
echo ""
echo "Step 3: Verifying installation..."
python3 -c "import numpy; import pandas; print('✓ numpy version:', numpy.__version__); print('✓ pandas version:', pandas.__version__)" && \
    echo -e "${GREEN}Dependencies fixed successfully!${NC}" || \
    echo -e "${RED}Installation failed. Try: pip install numpy==1.24.3 pandas==2.0.3${NC}"

echo ""
echo "You can now run: python check_setup.py"

