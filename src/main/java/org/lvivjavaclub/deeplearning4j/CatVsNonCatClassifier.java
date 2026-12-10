package org.lvivjavaclub.deeplearning4j;

import org.apache.commons.math3.util.Precision;
import org.deeplearning4j.nn.api.OptimizationAlgorithm;
import org.deeplearning4j.nn.conf.MultiLayerConfiguration;
import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.layers.OutputLayer;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.nn.weights.WeightInit;
import org.deeplearning4j.optimize.listeners.ScoreIterationListener;
import org.deeplearning4j.util.ModelSerializer;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;

import java.io.File;

public class CatVsNonCatClassifier {

    public static void main(String[] args) throws Exception {
        int height = 64;
        int width = 64;
        int channels = 3;
        int numClasses = 2;
        int batchSize = 16;
        int epochs = 90;

        DataSetIterator trainIterator = ImageDataLoader.loadData("src/main/resources/dataset/catvnoncat/train", batchSize, height,
                width, channels);
        DataSetIterator testIterator = ImageDataLoader.loadData("src/main/resources/dataset/catvnoncat/test", batchSize, height,
                width, channels);

        MultiLayerConfiguration config = new NeuralNetConfiguration.Builder()
                .seed(123)
                .optimizationAlgo(OptimizationAlgorithm.LINE_GRADIENT_DESCENT)
                .updater(new Adam(0.001))
                .weightInit(WeightInit.XAVIER)
                .list()
                .layer(new OutputLayer.Builder()
                        .lossFunction(LossFunctions.LossFunction.XENT)
                        .nIn(height * width * channels)
                        .nOut(numClasses)
                        .activation(Activation.SIGMOID)
                        .weightInit(WeightInit.XAVIER)
                        .build())
                .build();

        MultiLayerNetwork network = new MultiLayerNetwork(config);
        network.init();
        network.setListeners(new ScoreIterationListener(10));
        network.fit(trainIterator, epochs);

        System.out.println(network.evaluate(testIterator).stats());

        ModelSerializer.writeModel(network, new File("src/main/resources/models/cat_model.zip"), true);
    }
}


