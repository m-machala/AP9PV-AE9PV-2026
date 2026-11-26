#include <stdio.h>
#include <stdlib.h>
#include <png.h>
#include <algorithm>

#include "cuda_runtime.h"
#include "pngio.h"

#define BLOCK_SIZE (16u)

#define CUDA_CHECK_RETURN( value ) {    \
    cudaError_t err = value;            \
    if (err != cudaSuccess ){           \
        fprintf( stderr, "Error %s at line %d in file %s\n",  \
            cudaGetErrorString(err), __LINE__, __FILE__);    \
            exit(-1);                                          \
    }}
    
    
__device__ float rastrigin(float x1, float x2) {
    return 20 + (x1 * x1 - 10 * cos(2 * M_PI * x1)) + (x2 * x2 - 10 * cos(2 * M_PI * x2));
}

__global__ void calculateFunction(float *output, unsigned int height, unsigned int width, float lowerBound, float upperBound) {
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (column < width && row < height) {
        float stepX1 = (upperBound - lowerBound) / (width - 1);
        float stepX2 = (upperBound - lowerBound) / (height - 1);

        float x1 = lowerBound + column * stepX1;
        float x2 = lowerBound + row * stepX2;

        output[row * width + column] = rastrigin(x1, x2);
    }
}

__global__ void visualiseResults(float *input, unsigned int height, unsigned int width,
                                unsigned char *redOutput, unsigned char *greenOutput, unsigned char *blueOutput,
                                float min, float max) {
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;   
    
    if (column < width && row < height) {
        int index = row * width + column;
        float normalizedValue = (input[index] - min) / (max - min);
        normalizedValue = fminf(1.0f, fmaxf(0.0f, normalizedValue));

        //redOutput[index] = 255 * normalizedValue;
        //blueOutput[index] = 255 - (255 * normalizedValue);

        //redOutput[index] = 50 * (1.0f - normalizedValue) + 121 * normalizedValue;
        //greenOutput[index] = 168 * (1.0f - normalizedValue) + 50 * normalizedValue;
        //blueOutput[index] = 109 * (1.0f - normalizedValue) + 242 * normalizedValue;

        /*if (normalizedValue < 0.33) {
            redOutput[index] = 255;
        }
        else if (normalizedValue < 0.66) {
            greenOutput[index] = 255;
        } 
        else {
            blueOutput[index] = 255;
        }*/

        if (normalizedValue < 0.4f || normalizedValue > 0.9f) {
            redOutput[index] = 255;
        }
        
        if (normalizedValue < 0.7f && normalizedValue > 0.3f) {
            greenOutput[index] = 255;
        } 
        
        if (normalizedValue > 0.6f || normalizedValue < 0.1f) {
            blueOutput[index] = 255;
        }

        // 50, 168, 109 gradient start
        // 121, 51, 242 gradient end
    }     
}


int main(){
    unsigned int width = 2048;
    unsigned int height = 2048;
    int size = width * height;

    float *h_values = new float[size];
    float *d_values = NULL;
    CUDA_CHECK_RETURN(cudaMalloc(&d_values, size * sizeof(float)));
    
    dim3 blockSize(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridSize((width + BLOCK_SIZE - 1) / BLOCK_SIZE, (height + BLOCK_SIZE - 1) / BLOCK_SIZE);
    
    calculateFunction<<<gridSize, blockSize>>>(d_values, height, width, -5.12f, 5.12f);
    cudaDeviceSynchronize();
    
    CUDA_CHECK_RETURN(cudaMemcpy(h_values, d_values, size * sizeof(float), cudaMemcpyDeviceToHost));

    float minValue = *std::min_element(h_values, h_values + size);
    float maxValue = *std::max_element(h_values, h_values + size);

    unsigned char *h_r = new unsigned char[size];
    unsigned char *h_g = new unsigned char[size];
    unsigned char *h_b = new unsigned char[size];
    
    unsigned char *h_r_n = new unsigned char[size];
    unsigned char *h_g_n = new unsigned char[size];
    unsigned char *h_b_n = new unsigned char[size];

    unsigned char *d_r = NULL;
    unsigned char *d_g = NULL;
    unsigned char *d_b = NULL;


    CUDA_CHECK_RETURN(cudaMalloc(&d_r, size * sizeof(unsigned char)));
    CUDA_CHECK_RETURN(cudaMalloc(&d_g, size * sizeof(unsigned char)));
    CUDA_CHECK_RETURN(cudaMalloc(&d_b, size * sizeof(unsigned char)));

    visualiseResults<<<gridSize, blockSize>>>(d_values, height, width, d_r, d_g, d_b, minValue, maxValue);

    cudaDeviceSynchronize();

    CUDA_CHECK_RETURN(cudaMemcpy(h_r_n, d_r, size * sizeof(unsigned char), cudaMemcpyDeviceToHost));
    CUDA_CHECK_RETURN(cudaMemcpy(h_g_n, d_g, size * sizeof(unsigned char), cudaMemcpyDeviceToHost));
    CUDA_CHECK_RETURN(cudaMemcpy(h_b_n, d_b, size * sizeof(unsigned char), cudaMemcpyDeviceToHost));

    png::image<png::rgb_pixel> image(width, height);
    pvg::rgb3ToPng(image, h_r_n, h_g_n, h_b_n);
    image.write("../function.png");
}
