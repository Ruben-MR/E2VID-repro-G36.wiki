Welcome to the E2VID-repro-G36 wiki!

This repository contains the files and documentations of the reproducibility project carried out by Group 36 for the Deep Learning course from TUD (academic course 2021/22). The project focuses on the work done in **High Speed and High Dynamic Range Video with an Event Camera** by H. Rebecq et al. ([ref](https://arxiv.org/abs/1906.07165)).

We will start by presenting the scope and focus of the original paper, in [**Paper Description**](#paper-description), followed by an explanation of the previously available code [**Previously available code**](#previously-available-code) and the dataset organization [**Dataset description**](#dataset-description). We will then move on to the work done in our reproducibility work, the advances and scripts we developed in an attempt to reproduce the results as well as the final takeaways from the project [**Work done**](#work-done-in-the-project).

## Paper Description

The reproduced paper, **"High Speed and High Dynamic Range Video with an Event Camera""** ([ref](https://arxiv.org/abs/1906.07165)) aims to develop a deep neural network for converting the data recorded by an event-based camera into a frame-by-frame video, as recorded by usual cameras. Event cameras measure changes in intensity in the form of asynchronous pixel-wise events, which encode the time, pixel location of the change and polarity of the brightness change. Such cameras provide much higher dynamic range than normal cameras, are robust to motion blur and present a latency in the order of microseconds.

However, the reconstruction of images from a stream of events is a difficult problem due to noise and differences in sensitivity between the regions of the camera's sensor. The authors propose a U-Net-like architecture ([ref](https://link-springer-com.tudelft.idm.oclc.org/chapter/10.1007/978-3-319-24574-4_28)) for reconstructing the images from event information encoded in tensors, as described in [incoming sections](#dataset-description).



## Previously available code

The authors had their code openly available on [GitHub](https://github.com/uzh-rpg/rpg_e2vid), the code was neatly organized, and provided with scripts for running ...

## Dataset description

The dataset used by the authors is also openly available on the project's webpage on ETH's website [see here](https://rpg.ifi.uzh.ch/E2VID.html). The dataset ...

## Work done in the project

With all this, we had to develop a way to first load the data for feeding the network, as well as for computing the custom loss function defined by the authors. ...