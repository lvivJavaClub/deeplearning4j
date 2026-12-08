package org.lvivjavaclub.deeplearning4j.cnn;

import org.deeplearning4j.nn.conf.ConvolutionMode;
import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.inputs.InputType;
import org.deeplearning4j.nn.conf.layers.ConvolutionLayer;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

public class ConvolutionLayerDemo {

    public static void main(String[] args) {

        INDArray image = Nd4j.createFromArray(
                0f, 0f, 1f, 1f, 1f,
                0f, 0f, 1f, 1f, 1f,
                0f, 0f, 1f, 1f, 1f,
                0f, 0f, 1f, 1f, 1f,
                0f, 0f, 1f, 1f, 1f
        ).reshape(1, 1, 5, 5);

        var config = new NeuralNetConfiguration.Builder()
                .seed(42)
                .list()
                .layer(new ConvolutionLayer.Builder(3, 3)
                        .nIn(1)
                        .nOut(3)
                        .stride(1, 1)
                        .padding(0, 0)
                        .convolutionMode(ConvolutionMode.Truncate)
                        .activation(Activation.IDENTITY)
                        .build())
                .setInputType(InputType.convolutional(5, 5, 1))
                .build();

        MultiLayerNetwork network =
                new MultiLayerNetwork(config);

        network.init();

        // Initially, the kernel is randomly initialized.
        System.out.println("Initial weights:");
        System.out.println(network.getLayer(0).getParam("W"));

        System.out.println("Initial feature map:");
        System.out.println(network.output(image, false));

        // Replace random weights with our own kernel.
        INDArray kernel = Nd4j.createFromArray(
                -1f, 0f, 1f,
                -1f, 0f, 1f,
                -1f, 0f, 1f
        ).reshape(1, 1, 3, 3);

        network.getLayer(0).getParam("W").assign(kernel);
        network.getLayer(0).getParam("b").assign(0);

        System.out.println("Manually assigned kernel:");
        System.out.println(network.getLayer(0).getParam("W"));

        System.out.println("Feature map:");
        System.out.println(network.output(image, false));
    }
}