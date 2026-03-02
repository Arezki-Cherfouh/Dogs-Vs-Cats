import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1" 

import tensorflow as tf
import numpy as np
from tensorflow.keras.utils import load_img, img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

model = tf.keras.models.load_model('dog_cat_model.keras', compile=False)

test_dir = 'test'
if not os.path.exists(test_dir):
    os.makedirs(test_dir)
else:
    print(f"{'FILENAME':<20} {'RAW SCORE':<12} {'CONF':<8} {'LABEL'}")
    print("-" * 55)
    for filename in os.listdir(test_dir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            path = os.path.join(test_dir, filename)
            
            # Load and Preprocess
            img = load_img(path, target_size=(224, 224))
            img_array = img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            
            # IMPORTANT: This must match the training preprocessing
            img_array = preprocess_input(img_array)

            # Predict
            raw_score = model.predict(img_array, verbose=0)[0][0]
            
            # Logic: Close to 1.0 is DOG, Close to 0.0 is CAT
            if raw_score > 0.5:
                label = "DOG"
                conf = raw_score * 100
            else:
                label = "CAT"
                conf = (1 - raw_score) * 100
            
            print(f"{filename:<20} {raw_score:<12.4f} {conf:>5.1f}% {label}")



# import tensorflow as tf
# import numpy as np
# import os
# from tensorflow.keras.utils import load_img, img_to_array
# from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# # Load the .keras model
# model = tf.keras.models.load_model('dog_cat_model.keras')
# test_dir = 'test'

# if not os.path.exists(test_dir):
#     os.makedirs(test_dir)
#     print(f"Please add images to the '{test_dir}' folder and run again.")
# else:
#     for filename in os.listdir(test_dir):
#         if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
#             path = os.path.join(test_dir, filename)
            
#             # Load and Preprocess
#             img = load_img(path, target_size=(224, 224))
#             img_array = img_to_array(img)
#             img_array = np.expand_dims(img_array, axis=0)
#             img_array = preprocess_input(img_array)

#             # Predict
#             prediction = model.predict(img_array, verbose=0)[0][0]
            
#             # Threshold 0.5: Cat < 0.5, Dog > 0.5
#             label = "dog" if prediction > 0.5 else "cat"
#             confidence = prediction if prediction > 0.5 else (1 - prediction)
            
#             print(f"{filename} {confidence*100:.1f}% {label}")