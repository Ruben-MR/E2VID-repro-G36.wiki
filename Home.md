Welcome to the E2VID-repro-G36 wiki!

This repository contains the files and documentations of the reproducibility project carried out by Group 36 for the Deep Learning course from TUD (academic course 2021/22). The project focuses on the work done in **High Speed and High Dynamic Range Video with an Event Camera** by H. Rebecq et al. ([ref](https://arxiv.org/abs/1906.07165)).

***WE SHOULD ADDRESS HERE THE RELEVANCE OF DOING A REPRODUCIBILITY PROJECT***

We will start by presenting the scope and focus of the original paper, in [**Paper Description**](#paper-description), followed by an explanation of the previously available code [**Previously available code**](#previously-available-code) and the dataset organization [**Dataset description**](#dataset-description). We will then move on to the work done in our reproducibility work, the advances and scripts we developed in an attempt to reproduce the results [**Work done**](#work-done-in-the-project) and finish with the final takeaways from the project and comparison with the results from the authors in the [**Conclusion**](#conclusion).

***

## Paper Description

The reproduced paper, **"High Speed and High Dynamic Range Video with an Event Camera""** ([ref](https://arxiv.org/abs/1906.07165)) aims to develop a deep neural network for converting the data recorded by an event-based camera into a frame-by-frame video, as recorded by usual cameras. Event cameras measure changes in intensity in the form of asynchronous pixel-wise events, which encode the time, pixel location of the change, and polarity of the brightness change. Such cameras provide much higher dynamic range than normal cameras, are robust to motion blur, and present a latency in the order of microseconds.

However, the reconstruction of images from a stream of events is a difficult problem due to noise and sensitivity differences between regions of the camera's sensor. The authors propose a U-Net-like architecture ([ref](https://link-springer-com.tudelft.idm.oclc.org/chapter/10.1007/978-3-319-24574-4_28)) for reconstructing the images from event information encoded in tensors, as described in [incoming sections](#dataset-description).

![Network](https://github.com/Ruben-MR/E2VID-repro-G36/blob/main/Images_for_wiki/Network.png)
Fig. 1 Network architecture as described in the [paper](https://arxiv.org/abs/1906.07165), with 3 encoder and decoder layers, 2 residual blocks and a head and tail convolutional blocks. Skip connections are considered between symmetric layers. Each encoder block (b) is composed by a down-sampling convolutional block with a stride of 2 and a recurrent convolutional LSTM block.

***

## Previously available code

The authors released their code on [GitHub](https://github.com/uzh-rpg/rpg_e2vid), the code was neatly organized, and provided with scripts for running a demonstration of the network, using a pre-trained classifier and a toy dataset (although the latter was formatted in a way different to that of the original dataset, which difficulted the task of reading and comprehending the dataset). The repository also contained the necessary files for fully instantiating the [network](https://github.com/uzh-rpg/rpg_e2vid/tree/master/model), with the hyperparameters described in the paper. 

It also contained a number of utility classes for event tensor preprocessing and post-processing, even beyond the scope of the modifications stated in the original paper. In particular, in addition to the [EventPreprocessor](https://github.com/uzh-rpg/rpg_e2vid/blob/master/utils/inference_utils.py#L56) and [Intensity Rescaler](https://github.com/uzh-rpg/rpg_e2vid/blob/master/utils/inference_utils.py#L112) classes defined in the paper, it also included others, such as an [Unsharp Mask Filter](https://github.com/uzh-rpg/rpg_e2vid/blob/master/utils/inference_utils.py#L260) or [CropParameters](https://github.com/uzh-rpg/rpg_e2vid/blob/master/utils/inference_utils.py#L310), which were not mentioned in the paper but were used in the sample [reconstruction class](https://github.com/uzh-rpg/rpg_e2vid/blob/master/image_reconstructor.py).

The remaining code was provided specifically for running the demo of the reconstruction or for integration of the system with ROS, which was not particularly relevant for our purpose.

***

## Dataset description

The dataset used by the authors is also openly available on the project's webpage on ETH's website [see here](https://rpg.ifi.uzh.ch/E2VID.html), although only one of us was actually capable of downloading the dataset through namely link. The dataset was manually created by the authors by recording images from the MS-COCO dataset ([ref](https://link-springer-com.tudelft.idm.oclc.org/chapter/10.1007/978-3-319-10602-1_48)) with an event camera while moving it with respect to the image. Each sequence was approximately 2 seconds in duration and contained 50-60 ground-truth frames.

The authors reported a total of 1000 sequences, split in training and validations sets of 950 and 50 sequences, respectively, which were located under a subfolder within every sequence's own folder. In addition to the frames subfolder, another two subfolders were found for every sequence, one of them containing the flow tensors obtained from FlowNet2 ([see ref](https://openaccess.thecvf.com/content_cvpr_2017/html/Ilg_FlowNet_2.0_Evolution_CVPR_2017_paper.html)); and the other containing the event tensors themselves. With all this contents, the dataset accounted for nothing but 84Gb, which makes it very difficult to work on platforms like Google Collab, which require the presence of the dataset on the cloud. Additionally, we found out during the first training attempts that sequences 107 and 382 were missing from the dataset.

The flow tensors were required for performing the conversion of the frame at a certain timestep to the following one, as required for the temporal consistency term of the loss function defined by the authors. The event tensors, on the other hand, were provided already formatted according to the description provided in section 3.2 of the original paper. The tensors use 5 temporal bins per pixel, which gather the events recorded at approximately every 0.033 seconds, in order to match with the frame rate of the ground-truth images (which was not explicitly mentioned in the paper, but we had to find out by inspecting the timestamps of the data). Consequently, every event input tensor was of size 5x180x240, matching with the size of the event camera sensor. A depiction of the aforementioned folder structure can be found below:

+ ecoco_depthmaps_test
  + train
    + sequence_0000000000
      + flow (containing the flow tensors)
      + frames (containing the ground-truth frames)
      + VoxelGrid-betweenframes-5 (event tensors)
    + ...
    + sequence_0000000949
  + validation
    + sequence_0000000950
    + ...
    + sequence_0000000999

***

## Work done in the project

Considering all this, the objective of the reproducibility project was to determine whether the results obtained by the authors were, indeed, reproducible. However, the extensive training of the network over the entire training data (including possible perturbations at the input) and the lack of code for loading the data, defining the loss function and training the network (which proved to be non-trivial), forced us to attempting to reproduce the results using a smaller subset of the training data and training for a smaller number of epochs.

### Loading the data

In order to load the data and being able to properly define our own version of the DataSet class required for pytorch's DataLoader, we created a number of functions that load the flowmaps, event tensors and frames from a specific sequence and for a specific sequence duration/length. One DataSet class was created for the train set and another for the validation set. The indexation needs to be numerical and so, we had to come up with a way for indexing sequences organized in folders in a numerical way. 

### Defining the loss function

The loss function, as hinted above, was not provided by the authors themselves in their repository. The function was extensively described in the paper, but its implementation, due to the incorporation of flowmap warping, posed some challenges in their creation. 

Another factor that affected the outcomes of our reproduction was the fact that the authors did not consider the temporal consistency term in the loss function for the first two iterations of each sequence's prediction. Considering that the authors unrolled the network for 40 timesteps, it is understandable that they could afford to do that. However, as we will comment in the following section, training the network for such a large number of timesteps proved impossible due to limited hardware capacity, and 2 timesteps became a fraction of the sequence duration that was difficult to neglect.

### Defining the training loop

Considering the recurrent nature of the network, the training loop had to be defined in such a way that not single event tensors, but consecutive event tensor would be fed to the network, so that it could properly learn to consider previous output (more concretely, previous hidden states) in the computation of subsequent outputs. It is for that reason that data would be fed to the network in the form of 5-dimensional tensors of dimensions **(batch_size x sequence_length x num_bins x height x width)**, in which *num_bins* is equal to 5, as indicated in previous sections.



## Conclusion


