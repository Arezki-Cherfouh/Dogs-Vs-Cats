import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow.keras import layers, models, applications

# 1. Load Dataset
# When as_supervised=True, Oxford Pet returns (image, breed_label)
# There are 37 breeds. We must map them to Cat (0) or Dog (1)
(ds_train, ds_test), info = tfds.load(
    'oxford_iiit_pet',
    split=['train', 'test'],
    as_supervised=True,
    with_info=True
)

# Oxford Pet Breed Mapping (0-11 are Cats, 12-36 are Dogs)
def map_to_binary(image, breed_label):
    image = tf.image.resize(image, (224, 224))
    image = applications.mobilenet_v2.preprocess_input(image)
    # Label 1 (Dog) if breed_label >= 12, else 0 (Cat)
    binary_label = tf.cast(breed_label >= 12, tf.float32)
    return image, binary_label

train_batches = ds_train.map(map_to_binary).shuffle(1000).batch(32).prefetch(tf.data.AUTOTUNE)
test_batches = ds_test.map(map_to_binary).batch(32).prefetch(tf.data.AUTOTUNE)

# --- VERIFICATION STEP ---
# Let's check if we actually have both 0s and 1s now
for imgs, lbls in train_batches.take(1):
    print(f"Labels in this batch: {lbls.numpy()}") 
    # You should see a mix of 0. and 1. here!
# --------------------------

# 2. Build Model
base_model = applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
base_model.trainable = False 

inputs = tf.keras.Input(shape=(224, 224, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(1, activation='sigmoid')(x) # Direct to output for stability

model = tf.keras.Model(inputs, outputs=x)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 3. Train
# Accuracy should start lower (e.g., 0.50 or 0.70) and climb. 
# If it hits 1.000 instantly, stop!
model.fit(train_batches, epochs=5, validation_data=test_batches)

model.save('dog_cat_model.keras')



# import tensorflow as tf
# import tensorflow_datasets as tfds
# from tensorflow.keras import layers, models, applications

# # 1. Load the Oxford-IIIT Pet Dataset
# # We use the 'species' label: 1 = Cat, 2 = Dog
# def preprocess_data(features):
#     image = tf.image.resize(features['image'], (224, 224))
#     image = applications.mobilenet_v2.preprocess_input(image)
#     # Convert labels: species 1(Cat)->0, 2(Dog)->1
#     label = features['species'] - 1
#     return image, label

# train_data = tfds.load('oxford_iiit_pet', split='train', with_info=False)
# val_data = tfds.load('oxford_iiit_pet', split='test', with_info=False)

# train_batches = train_data.map(preprocess_data).shuffle(1000).batch(32).prefetch(tf.data.AUTOTUNE)
# val_batches = val_data.map(preprocess_data).batch(32).prefetch(tf.data.AUTOTUNE)

# # 2. Build Model using Transfer Learning
# base_model = applications.MobileNetV2(input_shape=(224, 224, 3), 
#                                       include_top=False, 
#                                       weights='imagenet')
# base_model.trainable = False 

# model = models.Sequential([
#     base_model,
#     layers.GlobalAveragePooling2D(),
#     layers.Dropout(0.2),
#     layers.Dense(1, activation='sigmoid')
# ])

# model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# # 3. Train
# print("Training started...")
# model.fit(train_batches, epochs=5, validation_data=val_batches)

# # 4. Save Model in .keras format
# model.save('dog_cat_model.keras')
# print("Model saved as dog_cat_model.keras")