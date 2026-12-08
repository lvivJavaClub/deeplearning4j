package org.lvivjavaclub.deeplearning4j.cnn;

import org.datavec.api.io.labels.ParentPathLabelGenerator;
import org.datavec.api.split.FileSplit;
import org.datavec.image.loader.NativeImageLoader;
import org.datavec.image.recordreader.ImageRecordReader;

import org.deeplearning4j.datasets.datavec.RecordReaderDataSetIterator;
import org.deeplearning4j.nn.conf.ConvolutionMode;
import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.inputs.InputType;
import org.deeplearning4j.nn.conf.layers.ConvolutionLayer;
import org.deeplearning4j.nn.conf.layers.DenseLayer;
import org.deeplearning4j.nn.conf.layers.OutputLayer;
import org.deeplearning4j.nn.conf.layers.SubsamplingLayer;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.nn.weights.WeightInit;
import org.deeplearning4j.optimize.listeners.ScoreIterationListener;
import org.deeplearning4j.util.ModelSerializer;

import org.nd4j.evaluation.classification.Evaluation;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.nd4j.linalg.dataset.api.preprocessor.ImagePreProcessingScaler;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;

import java.io.File;
import java.util.List;
import java.util.Random;

public class CatClassifier {

    public static final int HEIGHT = 32;
    public static final int WIDTH = 32;
    public static final int CHANNELS = 3;

    private static final int BATCH_SIZE = 32;
    private static final int NUM_CLASSES = 2;
    private static final int EPOCHS = 50;
    private static final long SEED = 42;

    public static MultiLayerNetwork createModel() {

        var config = new NeuralNetConfiguration.Builder()
                .seed(SEED)
                .weightInit(WeightInit.RELU)
                .updater(new Adam(0.001))

                .list()

                // Layer 0: Extract basic features
                .layer(new ConvolutionLayer.Builder(3, 3)
                        .nIn(CHANNELS)
                        .nOut(16)
                        .stride(1, 1)
                        .convolutionMode(ConvolutionMode.Same)
                        .activation(Activation.RELU)
                        .build())

                // Layer 1: Reduce spatial resolution
                .layer(new SubsamplingLayer.Builder(
                        SubsamplingLayer.PoolingType.MAX)
                        .kernelSize(2, 2)
                        .stride(2, 2)
                        .build())

                // Layer 2: Extract more complex features
                .layer(new ConvolutionLayer.Builder(3, 3)
                        .nOut(32)
                        .stride(1, 1)
                        .convolutionMode(ConvolutionMode.Same)
                        .activation(Activation.RELU)
                        .build())

                // Layer 3: Reduce spatial resolution again
                .layer(new SubsamplingLayer.Builder(
                        SubsamplingLayer.PoolingType.MAX)
                        .kernelSize(2, 2)
                        .stride(2, 2)
                        .build())

                // Layer 4: Combine extracted features
                .layer(new DenseLayer.Builder()
                        .nOut(64)
                        .activation(Activation.RELU)
                        .build())

                // Layer 5: Predict the class
                .layer(new OutputLayer.Builder(
                        LossFunctions.LossFunction.MCXENT)
                        .nOut(NUM_CLASSES)
                        .activation(Activation.SOFTMAX)
                        .build())

                .setInputType(
                        InputType.convolutional(
                                HEIGHT, WIDTH, CHANNELS
                        )
                )

                .build();

        MultiLayerNetwork model =
                new MultiLayerNetwork(config);

        model.init();

        return model;
    }

    public static DataSetIterator loadData(String path)
            throws Exception {

        FileSplit split = new FileSplit(
                new File(path),
                NativeImageLoader.ALLOWED_FORMATS,
                new Random(SEED)
        );

        ParentPathLabelGenerator labelGenerator =
                new ParentPathLabelGenerator();

        ImageRecordReader reader = new ImageRecordReader(
                HEIGHT,
                WIDTH,
                CHANNELS,
                labelGenerator
        );

        reader.initialize(split);

        // Verify that train and test use identical class indices.
        if (!reader.getLabels().equals(
                List.of("cat", "non-cat"))) {
            throw new IllegalStateException(
                    "Unexpected labels: " + reader.getLabels()
            );
        }

        DataSetIterator iterator =
                new RecordReaderDataSetIterator(
                        reader,
                        BATCH_SIZE,
                        1,
                        NUM_CLASSES
                );

        // Normalize image pixels to [0, 1].
        iterator.setPreProcessor(
                new ImagePreProcessingScaler(0, 1)
        );

        return iterator;
    }

    public static void main(String[] args) throws Exception {

        // 1. Load training and test data
        DataSetIterator train = loadData("src/main/resources/dataset/catvnoncat/train");
        DataSetIterator test = loadData("src/main/resources/dataset/catvnoncat/test");

        // 2. Create the neural network
        MultiLayerNetwork model = createModel();

        System.out.println(model.summary());

        // 3. Configure training logging
        model.setListeners(new ScoreIterationListener(50));

        // 4. Train the network
        for (int epoch = 0; epoch < EPOCHS; epoch++) {

            train.reset();
            model.fit(train);

            System.out.println(
                    "Completed epoch: " + (epoch + 1)
            );
        }

        // 5. Evaluate on unseen images
        test.reset();

        Evaluation evaluation = model.evaluate(test);

        System.out.println(evaluation.stats());

        // 6. Save trained model
        ModelSerializer.writeModel(
                model,
                new File("src/main/resources/models/cnn-cat-classifier.zip"),
                true
        );
    }
}