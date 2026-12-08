package org.lvivjavaclub.deeplearning4j.cnn;

import java.util.Arrays;

public class ConvolutionDemo {

    public static final double[][] IMAGE = {
            {0, 0, 1, 1, 1},
            {0, 0, 1, 1, 1},
            {0, 0, 1, 1, 1},
            {0, 0, 1, 1, 1},
            {0, 0, 1, 1, 1}
    };

    public static final double[][] KERNEL_VERTICAL = {
            {-1, 0, 1},
            {-1, 0, 1},
            {-1, 0, 1}
    };


    // Horizontal edge detection
    public static final double[][] KERNEL_HORIZONTAL = {
            {-1, -1, -1},
            { 0,  0,  0},
            { 1,  1,  1}
    };

    public static double[][] convolve(
            double[][] image,
            double[][] kernel,
            int stride,
            int padding
    ) {
        int height = image.length;
        int width = image[0].length;

        int kh = kernel.length;
        int kw = kernel[0].length;

        int outH = (height + 2 * padding - kh) / stride + 1;
        int outW = (width + 2 * padding - kw) / stride + 1;

        double[][] output = new double[outH][outW];

        for (int y = 0; y < outH; y++) {
            for (int x = 0; x < outW; x++) {

                double sum = 0;

                for (int i = 0; i < kh; i++) {
                    for (int j = 0; j < kw; j++) {

                        int iy = y * stride + i - padding;
                        int ix = x * stride + j - padding;

                        if (iy >= 0 && iy < height
                                && ix >= 0 && ix < width) {

                            sum += image[iy][ix]
                                    * kernel[i][j];
                        }
                    }
                }

                output[y][x] = sum;
            }
        }

        return output;
    }

    public static void print(double[][] matrix) {
        for (double[] row : matrix) {
            System.out.println(Arrays.toString(row));
        }
    }


    public static void main(String[] args) {

        double[][] result = convolve(
                IMAGE, KERNEL_VERTICAL, 1, 0
        );

        print(result);
    }
}