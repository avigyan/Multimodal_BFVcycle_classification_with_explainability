import numpy as np
import cv2
import tensorflow as tf
from sklearn.preprocessing import normalize
import seaborn as sns
from matplotlib import pyplot as plt
import pandas as pd
from matplotlib import colormaps as cm
import keras

class MultimodalExplainer:
    def __init__(self, model, model1_layer_name, video_layer_name="time_distributed"):
        """
        model: The full combined model
        model1_layer_name: The target Conv1D layer name in the 1D sequence branch
        video_layer_name: The name of the TimeDistributed layer
        """
        self.model = model
        self.model1_layer_name = model1_layer_name
        self.video_layer_name = video_layer_name

    def make_gradcam_heatmap_1d(self, input_1d, input_video, pred_index=None):
        """
        Generates Grad-CAM for the 1D Signal Branch.
        """        
        # 1D signal branch sub-model, layers accessed by name
        grad_model = tf.keras.models.Model(
            inputs=self.model.inputs,
            outputs=[self.model.get_layer(self.model1_layer_name).output, self.model.output]
        )

        with tf.GradientTape() as tape:
            # Cast inputs to float32
            inputs = [tf.cast(input_1d, tf.float32), tf.cast(input_video, tf.float32)]
            
            # Watch the conv layer variables
            conv_outputs, predictions = grad_model(inputs)
            
            if pred_index is None:
                pred_index = tf.argmax(predictions[0])
            
            class_channel = predictions[:, pred_index]

        # Extract gradients of the class score wrt feature map
        grads = tape.gradient(class_channel, conv_outputs)
        
        # Pool the gradients over the time steps (GlobalAveragePooling1D for importance weight)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1))

        # Multiply each channel in the feature map array by importance weight
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # Apply ReLU upon and normalize the heatmap
        heatmap = tf.maximum(heatmap, 0) 
        #heatmap = heatmap/ tf.math.reduce_max(heatmap)
        heatmap = tf.reshape(heatmap,[heatmap.shape[0],1])

        heatmap_trunc = heatmap[np.nonzero(tf.squeeze(input_1d))[0][0]:-1,:]
        
        return heatmap.numpy(), heatmap_trunc.numpy(), pred_index.numpy()

    def make_gradcam_heatmap_video(self, input_1d, input_video, pred_index=None):
        """
        Generates Grad-CAM for the video/2D image sequence Branch in two steps
        1. Temporal: Find the most important frame.
        2. Spatial: Visualize important areas on that frame.
        """
        # Step 1: Temporal Importance (which frame is most important)
        # accessing the output of the TimeDistributed layer (Input to LSTM)
        td_layer = self.model.get_layer(self.video_layer_name)
        
        grad_model = tf.keras.models.Model(
            inputs=self.model.inputs,
            outputs=[td_layer.output, self.model.output]
        )

        with tf.GradientTape() as tape:
            inputs = [tf.cast(input_1d, tf.float32), tf.cast(input_video, tf.float32)]
            # encoded_seq shape: (Batch, Frames, Features) -> (1, 70, 512)
            encoded_seq, predictions = grad_model(inputs)
            if pred_index is None:
                pred_index = tf.argmax(predictions[0])
            class_channel = predictions[:, pred_index]

        # Gradients of prediction w.r.t the frame encodings
        grads = tape.gradient(class_channel, encoded_seq) # Shape: (1, 70, 512)
        grads = grads[:,np.nonzero(tf.squeeze(input_1d))[0][0]:-1,:] # Shape: (1, actual nonzero signal length, 512)

        # Calculating importance of each frame (average gradient magnitude per frame)
        frame_importance = tf.reduce_mean(tf.abs(grads), axis=2) # Shape: (1, actual nonzero signal length)
        best_frame_idx = tf.argmax(frame_importance[0]).numpy()
        
        # Getting the specific gradient vector for the best frame to use as weights
        # Shape: (512,)
        feature_weights = grads[0, best_frame_idx, :] 

        # Step 2: Spatial Importance - accessing the inner VGG16 model inside the TimeDistributed wrapper
        inner_model = td_layer.layer
        
        # Last convolutional layer in VGG16  - 'block5_conv3'
        # a small model created just for the VGG16 part
        last_conv_layer_name = 'block5_conv3' 
                
        spatial_grad_model = tf.keras.models.Model(
                inputs=inner_model.inputs,
                outputs=inner_model.get_layer(last_conv_layer_name).output
            )
        
        # To get the specific frame image
        target_frame = input_video[0, np.nonzero(tf.squeeze(input_1d))[0][0] + best_frame_idx] # Shape (150, 152, 3)
        target_frame = np.expand_dims(target_frame, axis=0) # Shape (1, 150, 152, 3)

        # To get the feature maps for this frame
        feature_maps = spatial_grad_model(target_frame) # Shape (1, 9, 9, 512)
        feature_maps = feature_maps[0] # Shape (9, 9, 512)
        
        # To compute Grad-CAM: Multiply feature maps by the weights we calculated in Step 1
        heatmap = feature_maps @ feature_weights[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # Apply ReLU upon and normalize the heatmap
        heatmap = tf.maximum(heatmap, 0) 
        heatmap = heatmap/ tf.math.reduce_max(heatmap)
        
        return heatmap.numpy(), best_frame_idx, np.squeeze(target_frame)

    def visualize_1d(self, signal, heatmap, gt_label, pred_index, save_path="gradcam_1d.png"):
        plt.figure(figsize=(15, 4))
        current_ax = plt.gca()
        
        signal = signal[np.nonzero(np.squeeze(signal))[0][0]:-1]
        heatmap = np.swapaxes(normalize(heatmap), 0, 1)
        
        sns.heatmap(heatmap, ax=current_ax, cmap="jet")
        nBFVi = (signal - np.amin(signal)) / (np.amax(signal) - np.amin(signal))
        sns.lineplot(data = pd.DataFrame({'Frame Number': range(0, len(signal)), 'BFVi(a.u.)': nBFVi}).sort_values(by='Frame Number'),
                        x='Frame Number',y='BFVi(a.u.)', ax=current_ax)
		
        current_ax.invert_yaxis()
        current_ax.set_yticks(np.linspace(np.amin(nBFVi), np.amax(nBFVi), num=3))
        current_ax.set_xticks(range(0, len(signal), 10))
        current_ax.set_yticklabels(np.linspace(np.amin(nBFVi), np.amax(nBFVi), num=3), rotation = 'horizontal')
        current_ax.set_xticklabels(range(0, len(signal), 10), rotation = 'horizontal')
        current_ax.set_ylabel('BFVi(a.u.)')
        
        gt_label_str = "Acceptable" if gt_label==0 else "Noisy"
        pred_label_str = "Acceptable" if pred_index==0 else "Noisy"
            
        plt.title("GT Label: "
                + gt_label_str 
                + ", Prediction: "
                + pred_label_str 
                + ", Layer: Conv1D Activation")
        #plt.legend()
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

    def visualize_video_frame(self, frame, heatmap, save_path="gradcam_video.png"):
        # Rescale heatmap to a range 0-255
        heatmap = np.uint8(255 * heatmap)

        # Use jet colormap to colorize heatmap
        jet = cm.get_cmap("jet")

        jet_colors = jet(np.arange(256))[:, :3]
        jet_heatmap = jet_colors[heatmap]

        # Create an image with RGB colorized heatmap
        jet_heatmap = keras.utils.array_to_img(jet_heatmap)
        jet_heatmap = jet_heatmap.resize((frame.shape[1], frame.shape[0]))
        jet_heatmap = keras.utils.img_to_array(jet_heatmap)

        # Superimpose the heatmap on original image
        superimposed_img = jet_heatmap * 0.4 + frame
        superimposed_img = keras.utils.array_to_img(superimposed_img)

        # Save the superimposed image
        superimposed_img.save(save_path)
