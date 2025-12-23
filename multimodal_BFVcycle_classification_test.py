import numpy as np
import cv2
import glob
import os
import pydicom
import random
from keras.utils import to_categorical
from tensorflow.compat.v1 import ConfigProto
from tensorflow.compat.v1 import InteractiveSession
import tensorflow as tf
from keras.utils.data_utils import pad_sequences 
import scipy.io
import keras
from sklearn.metrics import confusion_matrix
from explainer_utilities import MultimodalExplainer

MAX_LENGTH =70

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
   
model = keras.models.load_model("multiModel.h5") 
print(model.summary())   

score = model.evaluate(generate_data(test_mat_ids,test_vid_ids), verbose=2,steps=len(test_mat_ids))
print("Test %s: %.2f%%" % (model.metrics_names[1], score[1]*100))


# Last conv1d before GlobalAveragePooling1D
target_1d_layer = 'conv1d_2' 
# The wrapper name for the 2D image sequence processing part
target_video_layer = 'time_distributed' 

explainer = MultimodalExplainer(model, target_1d_layer, target_video_layer)

temp = list(zip(test_mat_ids, test_vid_ids))
random.seed(None)
random.shuffle(temp)
test_mat_ids, test_vid_ids = zip(*temp)
# Getting sample from test generator
gen_test = generate_data(test_mat_ids, test_vid_ids)
(test_inputs, test_labels) = next(gen_test)
test_1d_signal = test_inputs[0] # Shape (1, 70, 1)
test_video = test_inputs[1]     # Shape (1, 70, 150, 152, 3)
gt_label = np.argmax(test_labels, axis=1)[0]

# Generating 1D Explanation
heatmap_1d, heatmap_trunc1d, pred_index = explainer.make_gradcam_heatmap_1d(test_1d_signal, test_video)
explainer.visualize_1d(test_1d_signal[0, :, 0], heatmap_trunc1d, gt_label, pred_index, save_path="explanation_1D_signal.png")

# Generating Video Explanation (Focuses on the most important frame)
heatmap_video, best_frame_idx, best_frame = explainer.make_gradcam_heatmap_video(test_1d_signal, test_video)
print(f"Most influential frame index: {np.nonzero(tf.squeeze(test_1d_signal))[0][0] + best_frame_idx}")
#original_frame = test_video[0, best_frame_idx, :, :, :]
explainer.visualize_video_frame(best_frame, heatmap_video, save_path="explanation_video_frame.png")

