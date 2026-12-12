"""Train MobileNetV2 on folders data/chest_xray/train and val with NORMAL/PNEUMONIA classes."""
import argparse
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers,models
def main():
    p=argparse.ArgumentParser(); p.add_argument("--data-dir",default="data/chest_xray"); p.add_argument("--epochs",type=int,default=5); p.add_argument("--output",default="models/xray_mobilenet.keras"); a=p.parse_args()
    root=Path(a.data_dir)
    train=tf.keras.utils.image_dataset_from_directory(root/"train",image_size=(224,224),batch_size=32,label_mode="binary")
    val=tf.keras.utils.image_dataset_from_directory(root/"val",image_size=(224,224),batch_size=32,label_mode="binary",shuffle=False)
    base=tf.keras.applications.MobileNetV2(input_shape=(224,224,3),include_top=False,weights="imagenet"); base.trainable=False
    inp=layers.Input((224,224,3)); x=tf.keras.applications.mobilenet_v2.preprocess_input(inp); x=base(x,training=False); x=layers.GlobalAveragePooling2D()(x); x=layers.Dropout(.25)(x); out=layers.Dense(1,activation="sigmoid")(x)
    model=models.Model(inp,out); model.compile(optimizer="adam",loss="binary_crossentropy",metrics=["accuracy",tf.keras.metrics.Precision(),tf.keras.metrics.Recall()])
    model.fit(train,validation_data=val,epochs=a.epochs); Path(a.output).parent.mkdir(exist_ok=True,parents=True); model.save(a.output)
    print("Saved model. Educational use only; not for diagnosis.")
if __name__=="__main__": main()
