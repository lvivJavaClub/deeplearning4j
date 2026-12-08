package org.lvivjavaclub.deeplearning4j.cnn;

import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.ops.transforms.Transforms;

public class ActivationDemo {

    public static void main(String[] args) {

        INDArray featureMap = Nd4j.create(new float[][]{
                {-3, 2, -1},
                {4, -2, 0}
        });

        System.out.println("Before ReLU:");
        System.out.println(featureMap);

        INDArray activated = Transforms.relu(featureMap, true);

        System.out.println("After ReLU:");
        System.out.println(activated);
    }
}