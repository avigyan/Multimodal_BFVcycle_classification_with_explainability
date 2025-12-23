import numpy as np
import cv2
import glob
import os
import pydicom
import random 
from keras.utils import to_categorical
from keras import Model
from tensorflow.compat.v1 import ConfigProto
from tensorflow.compat.v1 import InteractiveSession
import tensorflow as tf
from keras.applications.vgg16 import VGG16
from keras.layers import Input
from matplotlib import pyplot as plt
import scipy.io
from keras.utils.data_utils import pad_sequences
from keras.utils import to_categorical 
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.callbacks import ModelCheckpoint
import keras
from sklearn.metrics import confusion_matrix
from tensorflow.keras.layers import concatenate
from keras.utils import plot_model

MAX_LENGTH =70

def model_2Dimg_seq(frames, channels,  rows, columns): 
    video = Input(shape=(frames, rows, columns,channels))
    cnn_base = VGG16(input_shape=(rows, columns,channels),
                 weights="imagenet", include_top=False)
    cnn_out = keras.layers.GlobalAveragePooling2D()(cnn_base.output)
    cnn = Model(inputs=cnn_base.input, outputs=cnn_out)
    cnn.trainable = False
    encoded_frames = keras.layers.TimeDistributed(cnn)(video)
    encoded_sequence = keras.layers.LSTM(256)(encoded_frames)
    hidden_layer = keras.layers.Dense(1024, activation="relu")(encoded_sequence)
    outputs = keras.layers.Dense(4, activation="relu")(hidden_layer)
    model = Model([video], outputs)
    return model

def model_1D_seq(MAX_LENGTH):
	input_layer = keras.layers.Input(shape=(MAX_LENGTH,1),dtype="float32")
	conv1 = keras.layers.Conv1D(filters=64, kernel_size=3, padding="same")(input_layer)
	conv1 = keras.layers.BatchNormalization()(conv1)
	conv1 = keras.layers.ReLU()(conv1)
	
	conv2 = keras.layers.Conv1D(filters=64, kernel_size=3, padding="same")(conv1)
	conv2 = keras.layers.BatchNormalization()(conv2)
	conv2 = keras.layers.ReLU()(conv2)

	conv3 = keras.layers.Conv1D(filters=64, kernel_size=3, padding="same")(conv2)
	conv3 = keras.layers.BatchNormalization()(conv3)
	conv3 = keras.layers.ReLU()(conv3)

	gap = keras.layers.GlobalAveragePooling1D()(conv3)

	output_layer = keras.layers.Dense(4, activation="relu")(gap)

	model = Model(inputs=input_layer, outputs=output_layer)
	return model

def generate_data(mat_ids,img_ids):	
	while True:
		
		for i in range(len(mat_ids)):        
			img_seq = pydicom.dcmread(img_ids[i])
			img_seq = img_seq.pixel_array
			if img_seq.shape[0]<MAX_LENGTH:
				temp = np.zeros((MAX_LENGTH - img_seq.shape[0],img_seq.shape[1],img_seq.shape[2]), dtype = 'uint8')
				#prepadding
				img_seq = np.concatenate((temp,img_seq),axis=0)
			elif img_seq.shape[0]>MAX_LENGTH:
				img_seq = img_seq[0:MAX_LENGTH,:,:]
			else:
				img_seq = img_seq

			category = int(img_ids[i].split(".")[-2].split("_")[3])-1  
			if category ==0:
				category = category
			elif category == 3:
				category = 1

			category = to_categorical(category,num_classes = 2)
			img_seq2 = np.zeros((img_seq.shape[0],150,152,3),dtype='uint8')
			for jj in range(img_seq.shape[0]):
				temp2 = cv2.resize(img_seq[jj,:,:], (0,0), fx=0.25, fy=0.25) 
				temp3 = cv2.merge((temp2,temp2,temp2))
				img_seq2[jj,:,:,:] = temp3

			category = category[np.newaxis,...]
                        
			cycle = np.ndarray.tolist(scipy.io.loadmat(mat_ids[i])["c"])
			padded_cycles = pad_sequences(cycle, maxlen=MAX_LENGTH,dtype="float32", padding="pre", truncating="post")							
			padded_cycles = np.expand_dims(padded_cycles,axis=2)
			yield ([padded_cycles,np.array([img_seq2])],category)
                     
cnt = 0
imglist=[]
num1=0
num4=0
matlist=[]

for root, dirs, files in os.walk("/mnt/c/Users/Avigyan Sinha/Documents/Private/waveformClassify/Multimodal/UniModal_wavecycle/cycles/"):
	for file in files:
		filename = file
		cnt +=1
		Id = file.split(".")[0].split("_")[0]
		strTrgh = file.split(".")[0].split("_")[1]
		endTrgh = file.split(".")[0].split("_")[2]
		label = int(file.split(".")[0].split("_")[3])
		if int(endTrgh) - int(strTrgh) + 1>15:
			if label == 1 or label==4:
				matlist.append(os.path.join(root,filename))
				if label==1:
					num1+=1
				elif label==4:
					num4+=1
					
for root, dirs, files in os.walk("/mnt/c/Users/Avigyan Sinha/Documents/Private/waveformClassify/Multimodal/downsampledImgs/"):
	for file in files:
		filename = file
		cnt +=1
		Id = file.split(".")[0].split("_")[0]
		strTrgh = file.split(".")[0].split("_")[1]
		endTrgh = file.split(".")[0].split("_")[2]
		label = int(file.split(".")[0].split("_")[3])
		if int(endTrgh) - int(strTrgh) + 1>15:
			if label == 1 or label==4:
				imglist.append(os.path.join(root,filename))
				if label==1:
					num1+=1
				elif label==4:
					num4+=1
		
imglist.sort()
matlist.sort()

temp = list(zip(matlist, imglist))
random.seed(42)
random.shuffle(temp)
matlist, imglist = zip(*temp)

final_train_id = int(len(matlist)*0.8)
final_val_id = int(len(matlist)*0.9)

train_mat_ids = matlist[:final_train_id]
val_mat_ids = matlist[final_train_id:final_val_id]
test_mat_ids = matlist[final_val_id:]

train_vid_ids = imglist[:final_train_id]
val_vid_ids = imglist[final_train_id:final_val_id]
test_vid_ids = imglist[final_val_id:]

model1 = model_1D_seq(MAX_LENGTH)
model2 = model_2Dimg_seq(MAX_LENGTH, 3, 150, 152)

combinedInput = concatenate([model1.output, model2.output])
x = keras.layers.Dense(4, activation="relu")(combinedInput)
x = keras.layers.Dense(2, activation="sigmoid")(x)
model = Model(inputs=[model1.input, model2.input], outputs=x)

model.compile(optimizer="adam",loss="binary_crossentropy",metrics=["accuracy"])
print(model.summary())
plot_model(model, to_file='model_plot.png', show_shapes=True, show_layer_names=True)

es = EarlyStopping(monitor='val_loss', mode='min', verbose=1, patience=80)
mc = ModelCheckpoint('multiModel.h5', monitor='val_accuracy', mode='max', verbose=1, save_best_only=True)
callbacks = [mc]

history = model.fit(
    generate_data(train_mat_ids,train_vid_ids)
    , steps_per_epoch = len(train_mat_ids) 
    , validation_data = generate_data(val_mat_ids,val_vid_ids)
    , validation_steps = len(val_mat_ids)
    , epochs = 700
    , verbose = 1
    , shuffle = False
    , initial_epoch = 0
    , callbacks=callbacks
    )
    
model = keras.models.load_model("multiModel.h5")    
score = model.evaluate(generate_data(test_mat_ids,test_vid_ids), verbose=2,steps=len(test_mat_ids))
print("%s: %.2f%%" % (model.metrics_names[1], score[1]*100))

plt.figure()
plt.plot(np.arange(0, len(history.history['accuracy'])),history.history['accuracy'])
plt.plot(np.arange(0, len(history.history['val_accuracy'])),history.history['val_accuracy'])
plt.title('model accuracy')
plt.ylabel('accuracy')
plt.xlabel('epoch')
plt.legend(['train', 'val'], loc='upper left')
plt.savefig('accuracy.png')
#plt.show()

plt.figure()
plt.plot(np.arange(0, len(history.history['loss'])),history.history['loss'])
plt.plot(np.arange(0, len(history.history['val_loss'])),history.history['val_loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch')
plt.legend(['train', 'val'], loc='upper left')
plt.savefig('loss.png')
#plt.show()
