#!/bin/bash
python3 data_creation.py
if [ $? -ne 0 ]; then echo "Error in data_creation.py"; exit 1; fi
python3 model_preprocessing.py
if [ $? -ne 0 ]; then echo "Error in model_preprocessing.py"; exit 1; fi
python3 model_preparation.py
if [ $? -ne 0 ]; then echo "Error in model_preparation.py"; exit 1; fi
python3 model_testing.py
if [ $? -ne 0 ]; then echo "Error in model_testing.py"; exit 1; fi
