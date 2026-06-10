import pickle
import os
import sys

print(f"Python Executable: {sys.executable}")
print(f"Current Working Directory: {os.getcwd()}")

if os.path.exists('model.pkl'):
    print(f"model.pkl found. Size: {os.path.getsize('model.pkl')} bytes")
    try:
        model = pickle.load(open('model.pkl', 'rb'))
        print("Model loaded successfully!")
        print(f"Model type: {type(model)}")
    except Exception as e:
        print(f"CRITICAL ERROR loading model: {e}")
        import traceback
        traceback.print_exc()
else:
    print("model.pkl NOT FOUND!")
