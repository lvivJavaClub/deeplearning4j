package org.lvivjavaclub.deeplearning4j.cnn;

public class PoolingDemo {

    public static void main(String[] args) {

        double[][] featureMap = {
                {1, 3, 2, 4},
                {5, 2, 1, 3},
                {2, 1, 6, 2},
                {1, 4, 3, 8}
        };

        double[][] result = maxPool(featureMap, 2, 2);

        ConvolutionDemo.print(result);
    }

    public static double[][] maxPool(
            double[][] input,
            int size,
            int stride
    ) {
        int outH = (input.length - size) / stride + 1;
        int outW = (input[0].length - size) / stride + 1;

        double[][] output = new double[outH][outW];

        for (int y = 0; y < outH; y++) {
            for (int x = 0; x < outW; x++) {

                double max = Double.NEGATIVE_INFINITY;

                for (int i = 0; i < size; i++) {
                    for (int j = 0; j < size; j++) {

                        max = Math.max(max,
                                input[y * stride + i]
                                        [x * stride + j]);
                    }
                }

                output[y][x] = max;
            }
        }

        return output;
    }
}