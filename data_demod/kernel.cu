/**
 * @file kernel.cu
 * @brief Demodulation procedure for DAS systems using GPU
 *
 * Data is imported via .mat file. Engine Matlab must be installed in OS.
 * Raw data is processed using GPU kenerls - USE CUDA RUNTIME 12.5
 * Result is converted into .mat files to be plot in MATLAB program.
 *
 * IMPORTANT : WINDOWS only
 *
 * @author Emmanuell Scolimoski
 * @date 2025-10-22
 * @version 1.0.0
 * @copyright Feel free to use this source for own projects and modify it in any kind.
 *
 TEST PARAMETERS
    FUT_size: 10000.000000
    REFR_INDEX: 1.468200
    SPEED: 204190476.774281
    SampleRate: 500000000.000000
    freq_pulso: 10000.000000
    n_segments: 10000.000000
    channels: 1.000000
    timeout_ms: 1200.000000
    Input_range: 2000.000000
    segmentSize: 48992.000000
    timeStamp: (empty)
 *
 */

 /**
 * @defgroup CUDA resources
 * @brief Libraries and definitions from CUDA driver resources
 */
#include <cuda_runtime.h>
#include <cuda.h>
#include <cufft.h>

 /**
 * @defgroup Standart resources
 * @brief Standart Libraries and definitions
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <fstream>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include <chrono>

#define _USE_MATH_DEFINES // Must be defined before including cmath or math.h
#include <math.h>

using namespace std;

/**
* @defgroup MATLAB resources
* @brief Libraries and definitions from MATLAB driver resources
*/
#include "mat.h"

/**
* @defgroup MATLAB resources
* @brief Libraries and definitions from MATLAB driver resources
*/
#pragma region Flags and Defines

#define DEBUG
//#define WRITE_RAW
#define TIME_DEBUG
#define WRITE_RESULT

// CUDA error checking macro
#define CUDA_CHECK(call) {\
    cudaError_t cuda_status = call;\
    if (cuda_status != cudaSuccess) {\
        std::cerr << "CUDA error: " << cudaGetErrorString(cuda_status) << " at " << __FILE__ << ":" << __LINE__ << std::endl;\
        exit(1);\
    }\
}

#pragma endregion

#pragma region Constants

/** @brief Maximum number of clients the server can handle. */
const int   num_cofficients = 9;

/** @brief Maximum number of clients the server can handle. */
const int   lThreadsPerBlock = 1024;

//const char* file = "Seno_100mVpp_100Hz_100ns_10kHz_EDFA60mA.mat";
const char* file = "output_500.mat";

/** @brief Maximum number of clients the server can handle. */
const char* name_data_var = "cut_matrix";

/** @brief Maximum number of clients the server can handle. */
const double sampleRate = 500e6;

/** @brief Maximum number of clients the server can handle. */
const double pulseWidth = 100e-9;

/** @brief Maximum number of clients the server can handle. */
const double repRate = 10000; // 10 kHz

/** @brief Maximum number of clients the server can handle. */
const double Df = 200e6;

/** @brief Maximum number of clients the server can handle. */
const double cutoff_frequency = (1 / pulseWidth) / (sampleRate / 2);

#pragma endregion

/**
* @defgroup MATLAB resources
* @brief Libraries and definitions from MATLAB driver resources
*/
#pragma region Structures & Globals

/**
 * @brief Structure to hold processing parameters.
 */
typedef struct {
    double sampleRate;
    double pulseWidth;
    double repRate;
    double Df;
    double nu;
    double f0;
    double lambda;
    double refractiveIndex;
    double ksi;
} ProcessingParams;

/**
 * @brief Structure to hold results.
 */
typedef struct {
    double* DataStrain;
    double* phaseSignal;
    double* time;
    double* distancePhase;
    size_t segmentNumber;
    size_t points_phase;
} Results;

/** @brief Maximum number of clients the server can handle. */
float* af_fir_low_pass = NULL;

#pragma endregion

/**
* @defgroup Function prototypes
* @brief Local functions used in main program
*/
#pragma region Function definitions

/**
 * @brief Experiment constants definition
 *
 * This function sets values defined for the experiment.
 *
 * @param   params: structed to be filled,
 * @param   sr: sampling rate of DAQ board,
 * @param   pw: pulse witdth used to travel in fiber,
 * @param   rr: frequency of pulse,
 * @param   df: AOM frequency shift.
 */
void init_processing_params(ProcessingParams* params,
    double sr,
    double pw,
    double rr,
    double df);

/**
 * @brief Process data matrix to phase matrix
 *
 * This function execute kernels to process data matrix into phase
 * values.
 *
 * @param   dados_matrix: input data matrix,
 * @param   segmentNumber: size of samples in segment,
 * @param   N: number of segments in time,
 * @param   params: structure with experiment paramenters,
 * @return  Results: structure with data processed
 */
static Results* process_das_data(double* dados_matrix,
    int segmentNumber,
    int N,
    const ProcessingParams* params);

/**
 * @brief Free data from main structure
 *
 * This function clear all data inside the structure
 *
 * @param   Results*: structure to be clean.
 */
static void free_results(Results* results);

/**
 * @brief Generate Low Pass filter coeficients
 *
 * Having a cutoff frequency, this function generates a 6th order
 * coeficients for filter low pass.
 *
 * @param   afCarrierSin: Cutoff frequency in hertz
 */
void gen_low_pass_coeffs(double cutoff);

/**
 * @brief Writes matrix in .mat format file
 *
 * This function writes defined matrix as file .mat with respective configuration
 * parameters.
 *
 * @param   filename: file name to be written,
 * @param   varname: name of matrix inside .mat file,
 * @param   matrix: data to be written,
 * @param   rows: number of rows of matrix to be written.
 * @param   cols: number of cols of matrix to be written.
 */
int write_matrix_to_mat(const char* filename,
    const char* varname,
    double* matrix,
    int rows,
    int cols);

#pragma endregion

/**
* @defgroup CUDA KERNELS
* @brief CUDA demodulation functions
*/
#pragma region CUDA KERNELS

/**
 * @brief Carrier generation for IQ demodulation process
 *
 * This function calculates carrier array for I and Q modulation.
 *
 * @param   afCarrierSin: Q carrier array,
 * @param   afCarrierCos: In carrier array,
 * @param   sampling_rate: DAQ sampling rate,
 * @param   fc: AOM frequency shift.
 */
__global__ void gen_carriers_kernel(float* afCarrierSin,
    float* afCarrierCos,
    size_t sampling_rate,
    size_t fc)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    double dFactor = (2 * M_PI * i) / (static_cast <double> (sampling_rate) / fc);
    afCarrierSin[i] = sin(dFactor);
    afCarrierCos[i] = cos(dFactor);
}

/**
 * @brief Mix carrier with data input
 *
 * This function calculates multiplication of each segment for respective carrier,
 * according I/Q demodulation.
 *
 * @param data: Data to be mixed with.
 * @param carrier_sin: Sin array.
 * @param carrier_cos: Cos array.
 * @param In: In component matrix.
 * @param Q: Q component matrix.
 * @param segments: Number os samples in segment.
 * @param points: Number of segments.
 */
__global__ void computeIQ_kernel(const double* data,
    const float* carrier_sin,
    const float* carrier_cos,
    double* In,
    double* Q,
    size_t segments,
    size_t points) {


    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < segments * points) {
        // Calculate which t element to use (cycles through t array)
        int t_index = idx % segments;  // This creates the cycling behavior

        In[idx] = data[idx] * carrier_cos[t_index];
        Q[idx] = data[idx] * carrier_sin[t_index];
    }
}

/**
 * @brief CUDA kernel for Finite Impulse Response (FIR) filter implementation
 *
 * This kernel performs FIR filtering on an input signal using a parallel approach
 * where each thread computes one output sample of the filtered signal.
 *
 * @param in              Input signal array (device memory)
 * @param out             Output filtered signal array (device memory)
 * @param pfCoefficients  FIR filter coefficients array (device memory)
 * @param lSourceLen      Length of the input signal
 * @param lNumCoefficients Number of filter coefficients (filter order + 1)
 */
__global__ void simple_filter(const double* in,
    double* out,
    float* pfCoefficients,
    int lSourceLen,
    int lNumCoefficients) {

    // Calculate global thread index in 1D grid
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize accumulator for convolution sum
    float fSum = 0.0f;

    // Calculate length of output signal after filtering
    // FIR filtering reduces signal length by (number of coefficients - 1)
    int lDestLen = (lSourceLen - lNumCoefficients);

    // Boundary check: only process threads that correspond to valid output samples
    if (i < lDestLen)
    {
        // FIR filter convolution operation
        // For each output sample i, compute weighted sum of input samples
        for (int j = 0; j < lNumCoefficients; j++)
        {
            // Convolution: multiply filter coefficients with delayed input samples
            // Index calculation: i + lNumCoefficients - j - 1
            // - Starts from the oldest sample needed for current output
            // - Moves toward newer samples as j increases
            fSum += pfCoefficients[j] * in[i + lNumCoefficients - j - 1];
        }
    }

    // Store the computed output sample
    // Note: Threads beyond lDestLen will write uninitialized memory!
    out[i] = fSum;
}

/**
 * @brief CUDA kernel for calculating phase angles from I/Q (In-phase/Quadrature) components
 *
 * This kernel computes the wrapped phase angle (in radians) for complex numbers
 * represented as separate I and Q components. Each thread processes one complex sample.
 *
 * The function computes: φ = atan2(Q, I) which is the angle of the complex number I + jQ
 * Result is in the range [-π, π] radians.
 *
 * @param In          Input array of In-phase (real) components (device memory)
 * @param Q           Input array of Quadrature (imaginary) components (device memory)
 * @param phiWrapped  Output array of wrapped phase angles in radians (device memory)
 * @param n           Number of complex samples to process
 */
__global__ void angle_kernel(const double* In,
    const double* Q,
    double* phiWrapped,
    int n) {
    // Calculate global thread index in 1D grid
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Boundary check: only process threads within valid data range
    if (idx < n) {
        /**
         * Calculate phase angle using atan2f (float precision)
         *
         * atan2f(Q, I) returns:
         *   - The angle in radians between the positive x-axis and the vector (I, Q)
         *   - Range: [-π, π] radians (-180° to 180°)
         *   - Handles all quadrants correctly and avoids division-by-zero issues
         *
         * Equivalent to: angle(In[idx] + j*Q[idx]) for complex numbers
         *
         * Note: Using atan2f (float) with double inputs may cause precision loss
         */
        phiWrapped[idx] = atan2f(Q[idx], In[idx]);
    }
}

/**
 * @brief CUDA kernel for spatial phase unwrapping on 2D data
 *
 * This kernel performs 1D phase unwrapping along the first dimension (segments)
 * of a 2D array stored in row-major order. It detects and corrects 2π phase jumps
 * between adjacent samples in each column.
 *
 * The algorithm processes the data as a 2D array with dimensions [points × segments]
 * where unwrapping occurs along the segment dimension for each point.
 *
 * @param phiWrapped      Input array of wrapped phase angles in radians (device memory)
 * @param phiUnwrapped    Output array of unwrapped phase angles (device memory)
 * @param segments        Number of segments (first dimension, unwrapping direction)
 * @param points          Number of points (second dimension, independent sequences)
 */
__global__ void unwrapSpatial_kernel(const double* phiWrapped,
    double* phiUnwrapped,
    size_t segments,
    size_t points) {

    // Calculate global thread index in 1D grid
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Boundary check: only process threads within valid data range
    if (idx < segments * points) {

        /**
         * Calculate indices for 2D array access
         * - Array is stored in row-major order: segments × points
         * - t_index: position within segment (cycling 0 to segments-1)
         * - The modulo operation creates column-wise processing
         */
        int t_index = idx % segments; // Position within current unwrapping sequence

        // First element in each unwrapping sequence - no previous value to compare
        if (t_index == 0) {
            phiUnwrapped[idx] = phiWrapped[idx];
        }
        else {
            /**
             * Calculate phase difference between current and previous sample
             * in the same unwrapping sequence
             */
            float diff = phiWrapped[idx] - phiWrapped[idx - 1];

            /**
             * Detect and correct 2π phase jumps
             * Principle: True phase differences should be < π in magnitude
             * Differences ≥ π indicate a phase wrap that needs correction
             */
            if (diff >= M_PI) {
                // Positive phase wrap: subtract 2π to bring back to continuous range
                phiUnwrapped[idx] = phiWrapped[idx] - 2 * M_PI;
            }
            else if (diff < -M_PI) {
                // Negative phase wrap: add 2π to bring back to continuous range  
                phiUnwrapped[idx] = phiWrapped[idx] + 2 * M_PI;
            }
            else {
                // No phase wrap detected - use original value
                phiUnwrapped[idx] = phiWrapped[idx];
            }
            /**
             * IMPORTANT LIMITATION:
             * This is a simplified approach that only handles immediate 2π jumps
             * between adjacent samples. For proper cumulative unwrapping, we need
             * to accumulate corrections across the entire sequence, which creates
             * sequential dependencies that are challenging for GPU parallelism.
             */
        }
    }
}

/**
 * @brief CUDA kernel for computing spatial differences with gauge length
 *
 * This kernel calculates finite differences between phase samples separated by
 * a specified gauge length. It operates on 2D data stored in row-major order
 * and computes differences along the segment dimension.
 *
 * The function is commonly used in distributed acoustic sensing (DAS) and
 * phase-based strain measurement applications.
 *
 * @param phiUnwrapped    Input array of unwrapped phase angles (device memory)
 * @param dPhiMatrixSDiff Output array of spatial differences (device memory)
 * @param segments        Number of segments (first dimension, difference direction)
 * @param points          Number of points (second dimension, independent sequences)
 * @param gaugeLength     Distance between samples for difference calculation
 */
__global__ void computeSpatialDiff_kernel(const double* phiUnwrapped,
    double* dPhiMatrixSDiff,
    size_t segments,
    size_t points,
    size_t gaugeLength) {

    // Calculate global thread index in 1D grid
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Boundary check: only process threads within valid data range
    if (idx < segments * points) {

        /**
         * Calculate indices for 2D array access
         * - Array is stored in row-major order: segments × points
         * - t_index: position within segment (0 to segments-1)
         * - The modulo operation enables column-wise processing
         */
        int t_index = idx % segments;  // Position within current sequence

        /**
         * Check if gauge length difference can be computed without exceeding array bounds
         * - We need at least 'gaugeLength' samples ahead in the current sequence
         * - For positions where t_index + gaugeLength <= segments, compute finite difference
         * - For boundary cases, copy the original value (no difference computed)
         */
        if ((t_index + gaugeLength) <= segments)
        {
            /**
             * Compute spatial difference with gauge length separation:
             * Δφ = φ[i + gaugeLength] - φ[i]
             *
             * This represents the phase change over spatial distance 'gaugeLength'
             * Commonly used to measure strain or temperature changes in DAS systems
             */
            dPhiMatrixSDiff[idx] = phiUnwrapped[idx + gaugeLength] - phiUnwrapped[idx];
        }
        else
        {
            /**
             * Boundary condition: insufficient samples ahead to compute difference
             * - Copy original phase value as placeholder
             * - Alternative approaches could use zero-padding, mirroring, or
             *   different boundary handling strategies
             */
            dPhiMatrixSDiff[idx] = phiUnwrapped[idx];
        }
    }
}

/**
 * @brief CUDA kernel for temporal phase unwrapping on 2D data
 *
 * This kernel performs 1D phase unwrapping along the temporal dimension (rows)
 * for each spatial position (column) in a 2D array. Each thread processes one
 * complete temporal sequence, maintaining cumulative phase corrections to
 * eliminate 2π jumps over time.
 *
 * The algorithm assumes data is stored in row-major order: time × space
 * where each column represents a temporal sequence at one spatial location.
 *
 * @param output  Output array of temporally unwrapped phase data (device memory)
 * @param input   Input array of wrapped phase data (device memory)
 * @param width   Number of columns (spatial positions)
 * @param height  Number of rows (temporal samples)
 */
__global__ void unwrapTemporalKernel(double* output,
    const double* input,
    int width,
    int height) {

    /**
    * Each thread processes one complete temporal sequence (one column)
    * This assignment enables efficient parallel processing of independent
    * spatial positions while maintaining sequential processing within each
    * temporal sequence
    */
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Boundary check: exit if column index exceeds data width
    if (col >= width) return;

    /**
     * Initialize first time point - no unwrapping needed for initial sample
     * The first sample in each temporal sequence serves as the reference
     */
    output[col] = input[col];

    /**
     * Cumulative phase correction accumulator
     * Tracks total 2π corrections needed to maintain phase continuity
     * across the entire temporal sequence
     */
    double cumulative_correction = 0.0;

    /**
     * Temporal unwrapping loop: process each time step sequentially
     * This loop cannot be parallelized due to data dependencies between
     * consecutive time samples
     */
    for (int row = 1; row < height; row++) {
        // Calculate linear indices for current and previous time steps
        int current_idx = row * width + col;
        int prev_idx = (row - 1) * width + col;

        // Retrieve phase values for current and previous time steps
        double current_val = input[current_idx];
        double prev_val = input[prev_idx];

        /**
         * Calculate phase difference between consecutive time samples
         * This detects instantaneous phase jumps that may indicate wrapping
         */
        double diff = current_val - prev_val;

        /**
         * Detect and accumulate 2π phase wrap corrections
         * Principle: True phase differences between consecutive samples
         * should be within [-π, π]. Larger differences indicate phase wraps.
         */
        if (diff > M_PI) {
            // Detected downward phase wrap: subtract 2π from cumulative correction
            cumulative_correction -= 2.0 * M_PI;
        }
        else if (diff < -M_PI) {
            // Detected upward phase wrap: add 2π to cumulative correction
            cumulative_correction += 2.0 * M_PI;
        }

        /**
         * Apply cumulative correction to current wrapped phase value
         * Unwrapped phase = Wrapped phase + 2π × k
         * where k is the integer chosen to minimize phase differences
         */
        output[current_idx] = current_val + cumulative_correction;
    }
}

#pragma endregion

int main() {

#ifdef DEBUG
    printf("\nDAS DEMOD TEST\n");
    printf("    Author: Emmanuell Scolimoski\n");
    printf("    Version: 1.0.0\n");
    printf("    Date: 10/10/2025\n");
#endif

#ifdef DEBUG
    int device_count;
    cudaGetDeviceCount(&device_count);

    for (int device = 0; device < device_count; device++) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, device);

        printf("Device %d: %s\n", device, prop.name);
        printf("  Compute Capability: %d.%d\n", prop.major, prop.minor);
        printf("  Max threads per block: %d\n", prop.maxThreadsPerBlock);
        printf("  Max blocks per multiprocessor: %d\n", prop.maxBlocksPerMultiProcessor);
        printf("  Max threads per multiprocessor: %d\n", prop.maxThreadsPerMultiProcessor);
        printf("  Max block dimensions: (%d, %d, %d)\n",
            prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
        printf("  Max grid dimensions: (%d, %d, %d)\n",
            prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
        printf("  Number of multiprocessors: %d\n", prop.multiProcessorCount);

        // Calculate theoretical maximum blocks
        int max_blocks = prop.multiProcessorCount * prop.maxBlocksPerMultiProcessor;
        printf("  Theoretical max blocks: %d\n", max_blocks);
    }

    // Loading file .mat - MATLAB generated
    printf("Loading Matlab raw data\n");
#endif // DEBUG

    //  Locals
    MATFile* pmatFile;      //  File with initial loaded data
    mxArray* pArray;        //  Array with converter .mat data
    size_t totalElements;   //  Total number of elements inside data

    double* matrix;        //  Matrix converted

    int rows, cols;         //  Size of matrix

    pmatFile = matOpen(file, "r"); // Open data .mat for reading
    if (pmatFile == NULL) {
#ifdef DEBUG
        printf("Error opening file %s\n", file);
#endif // DEBUG
        return 1;
    }

    // Get the Data variable
    pArray = matGetVariable(pmatFile, name_data_var);
    if (pArray == NULL) {
#ifdef DEBUG
        printf("%s variable not found\n", name_data_var);
#endif // DEBUG

        matClose(pmatFile);
        return 1;
    }

    // Get array dimensions
    rows = mxGetM(pArray);
    cols = mxGetN(pArray);
    totalElements = mxGetNumberOfElements(pArray);

    // Allocate local matrix for transpose
    matrix = (double*)malloc(totalElements * sizeof(double));

#ifdef DEBUG
    printf("%s dimensions: %d x %d (%zu elements)\n", name_data_var, rows, cols, totalElements);
    printf("Data type: %s\n", mxGetClassName(pArray));
#endif // DEBUG

    // Transfer data based on type
    if (mxIsDouble(pArray) && !mxIsComplex(pArray)) {
        // Direct copy for double arrays
        double* matlabData = mxGetPr(pArray);
        memcpy(matrix, matlabData, totalElements * sizeof(double));
#ifdef DEBUG
        printf("Successfully copied double data to local matrix\n");
#endif // DEBUG
    }
    else if (mxIsSingle(pArray) && !mxIsComplex(pArray)) {
        // Convert from single to double precision
        float* matlabData = (float*)mxGetData(pArray);
        for (size_t i = 0; i < totalElements; i++) {
            matrix[i] = (double)matlabData[i];
        }
#ifdef DEBUG
        printf("Converted single precision to double precision\n");
#endif // DEBUG
    }
    else if (mxIsInt32(pArray) && !mxIsComplex(pArray)) {
        // Convert from int32 to double
        int32_t* matlabData = (int32_t*)mxGetData(pArray);
        for (size_t i = 0; i < totalElements; i++) {
            matrix[i] = (double)matlabData[i];
        }
#ifdef DEBUG
        printf("Converted int32 to double\n");
#endif // DEBUG
    }
    else {
#ifdef DEBUG
        printf("Unsupported data type for %s\n", name_data_var);
#endif // DEBUG

        free(matrix);
        mxDestroyArray(pArray);
        matClose(pmatFile);
        return 1;
    }

    mxDestroyArray(pArray);
    matClose(pmatFile);

#ifdef WRITE_RAW
    // Write to .mat file
    int result = write_matrix_to_mat("output_demod_test.mat",
        "cut_matrix",
        (double*)matrix,
        rows,
        cols);
#endif // WRITE_RAW

    // Initialize processing parameters
    ProcessingParams params;
    init_processing_params(&params, sampleRate, pulseWidth, repRate, Df);

    // Process data
    Results* results = process_das_data(matrix, rows, cols, &params);

    // Cleanup
    free_results(results);

#ifdef DEBUG
    printf("Press any key to exit...\n");
#endif // DEBUG

    getchar();

    return 0;
}

#pragma region Processing functions

/**
 * @brief Process data matrix to phase matrix
 *
 * This function execute kernels to process data matrix into phase
 * values.
 *
 * @param   dados_matrix: input data matrix,
 * @param   segmentNumber: size of samples in segment,
 * @param   N: number of segments in time,
 * @param   params: structure with experiment paramenters,
 * @return  Results: structure with data processed
 */
void unwrapTemporalCSimple(double* output,
    const double* input,
    int width,
    int height) {
    // Initialize first row
    for (int col = 0; col < width; col++) {
        output[col] = input[col];
    }

    // Unwrap along temporal dimension for each spatial position
    for (int col = 0; col < width; col++) {
        double cumulative_correction = 0.0;

        for (int row = 1; row < height; row++) {
            int current_idx = row * width + col;
            int prev_idx = (row - 1) * width + col;

            double current_val = input[current_idx];
            double prev_val = input[prev_idx];

            double diff = current_val - prev_val;

            if (diff > M_PI) {
                cumulative_correction -= 2.0 * M_PI;
            }
            else if (diff < -M_PI) {
                cumulative_correction += 2.0 * M_PI;
            }

            output[current_idx] = current_val + cumulative_correction;
        }
    }
}

/**
 * @brief Process data matrix to phase matrix
 *
 * This function execute kernels to process data matrix into phase
 * values.
 *
 * @param   dados_matrix: input data matrix,
 * @param   segmentNumber: size of samples in segment,
 * @param   N: number of segments in time,
 * @param   params: structure with experiment paramenters,
 * @return  Results: structure with data processed
 */
static Results* process_das_data(double* dados_matrix,
    int segmentNumber,
    int N,
    const ProcessingParams* params) {

    // Create events for timing
    cudaEvent_t start, stop;

    // Initialize arrays
    double* d_dados = NULL;
    double* d_In = NULL;
    double* d_Q = NULL;
    double* d_In_filter = NULL;
    double* d_Q_filter = NULL;
    double* d_phiWrapped = NULL;
    double* d_unPhiWrapped = NULL;
    double* d_dPhiMatrixSDiffTUn = NULL;
    double* dPhiMatrixSDiffTUnwrapped = NULL;


    float* d_coeffs = NULL;
    float* d_sin = NULL;
    float* d_cos = NULL;

    float milliseconds = 0;

    size_t total_elements = segmentNumber * N;
    size_t data_size = total_elements * sizeof(double);
    size_t block_size = total_elements / lThreadsPerBlock;

    //  Generate filter coefficients
    gen_low_pass_coeffs(cutoff_frequency);

    // Allocate device memory
    CUDA_CHECK(cudaMalloc(&d_sin, segmentNumber * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cos, segmentNumber * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_coeffs, num_cofficients * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dados, data_size));
    CUDA_CHECK(cudaMalloc(&d_In, data_size));
    CUDA_CHECK(cudaMalloc(&d_Q, data_size));

    // Copy input data to device
    CUDA_CHECK(cudaMemcpy(d_dados, dados_matrix, data_size, cudaMemcpyHostToDevice));

    // Copy input data to device
    CUDA_CHECK(cudaMemcpy(d_coeffs, af_fir_low_pass, num_cofficients * sizeof(float), cudaMemcpyHostToDevice));

    //  Step 1: Generate carriers
#ifdef TIME_DEBUG
     // Record start event
    milliseconds = 0;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
#endif // TIME_DEBUG

    block_size = segmentNumber / lThreadsPerBlock;
    gen_carriers_kernel << <block_size, lThreadsPerBlock >> > (d_sin,
        d_cos,
        params->sampleRate,
        params->Df);

    CUDA_CHECK(cudaDeviceSynchronize());

#ifdef TIME_DEBUG
    // Record stop event
    cudaEventRecord(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
#ifdef DEBUG
    printf("GEN CARRIERS kernel execution time: %f ms\n", milliseconds);
#endif // DEBUG
    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
#endif // TIME_DEBUG

    // Step 2: Compute In-phase and Quadrature components
#ifdef TIME_DEBUG
    // Record start event
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
#endif // TIME_DEBUG

    block_size = total_elements / lThreadsPerBlock;
    computeIQ_kernel << <block_size, lThreadsPerBlock >> > (d_dados,
        d_sin,
        d_cos,
        d_In,
        d_Q,
        segmentNumber,
        N);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Wait for the stop event to complete
    cudaEventSynchronize(stop);
#ifdef TIME_DEBUG
    milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

#ifdef DEBUG
    printf("Compute IQ Kernel execution time: %f ms\n", milliseconds);
#endif // DEBUG
    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
#endif // TIME_DEBUG

    cudaFree(d_sin);
    cudaFree(d_cos);
    cudaFree(d_dados);

    // Filtering In process
    CUDA_CHECK(cudaMalloc(&d_In_filter, data_size));

#ifdef TIME_DEBUG
    // Start timer
    auto start_cpu = std::chrono::high_resolution_clock::now();
#endif // TIME_DEBUG

    simple_filter << <block_size, lThreadsPerBlock >> > (d_In,
        d_In_filter,
        d_coeffs,
        total_elements,
        num_cofficients);

    cudaDeviceSynchronize();

    // Reverse for backward filtering
    std::vector<double> temp(total_elements);
    cudaMemcpy(temp.data(), d_In_filter, data_size, cudaMemcpyDeviceToHost);
    std::reverse(temp.begin(), temp.end());
    cudaMemcpy(d_In, temp.data(), data_size, cudaMemcpyHostToDevice);

    simple_filter << <block_size, lThreadsPerBlock >> > (d_In,
        d_In_filter,
        d_coeffs,
        total_elements,
        num_cofficients);
    cudaDeviceSynchronize();


    cudaFree(d_In);

    // Reverse back and copy to host
    cudaMemcpy(temp.data(), d_In_filter, data_size, cudaMemcpyDeviceToHost);
    std::reverse(temp.begin(), temp.end());
    cudaMemcpy(d_In_filter, temp.data(), data_size, cudaMemcpyHostToDevice);

#ifdef TIME_DEBUG
    // Stop timer
    auto end_cpu = std::chrono::high_resolution_clock::now();

    // Calculate duration
    auto duration_cpu = std::chrono::duration_cast<std::chrono::microseconds>(end_cpu - start_cpu);
#ifdef DEBUG
    printf("Filter IN Kernel execution time: %f ms\n", duration_cpu.count() / 1000.0);
#endif // DEBUG
#endif // TIME_DEBUG

    // Filtering Q process
    CUDA_CHECK(cudaMalloc(&d_Q_filter, data_size));

#ifdef TIME_DEBUG
    // Start timer
    start_cpu = std::chrono::high_resolution_clock::now();
#endif // TIME_DEBUG

    simple_filter << <block_size, lThreadsPerBlock >> > (d_Q,
        d_Q_filter,
        d_coeffs,
        total_elements,
        num_cofficients);
    cudaDeviceSynchronize();

    // Reverse for backward filtering
    cudaMemcpy(temp.data(), d_Q_filter, data_size, cudaMemcpyDeviceToHost);
    std::reverse(temp.begin(), temp.end());
    cudaMemcpy(d_Q, temp.data(), data_size, cudaMemcpyHostToDevice);

    simple_filter << <block_size, lThreadsPerBlock >> > (d_Q,
        d_Q_filter,
        d_coeffs,
        total_elements,
        num_cofficients);
    cudaDeviceSynchronize();
    cudaFree(d_Q);

    // Reverse back and copy to host
    cudaMemcpy(temp.data(), d_Q_filter, data_size, cudaMemcpyDeviceToHost);
    std::reverse(temp.begin(), temp.end());
    cudaMemcpy(d_Q_filter, temp.data(), data_size, cudaMemcpyHostToDevice);
#ifdef TIME_DEBUG
    // Stop timer
    end_cpu = std::chrono::high_resolution_clock::now();

    // Calculate duration
    duration_cpu = std::chrono::duration_cast<std::chrono::microseconds>(end_cpu - start_cpu);
#ifdef DEBUG
    printf("Filter Q Kernel execution time: %f ms\n", duration_cpu.count() / 1000.0);
#endif // DEBUG
#endif // TIME_DEBUG

    //  ArcTg processing
    CUDA_CHECK(cudaMalloc(&d_phiWrapped, data_size));

#ifdef TIME_DEBUG
    // Record start event
    milliseconds = 0;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
#endif // TIME_DEBUG

    angle_kernel << <block_size, lThreadsPerBlock >> > (d_In_filter,
        d_Q_filter,
        d_phiWrapped,
        total_elements);
    cudaDeviceSynchronize();
#ifdef TIME_DEBUG
    // Record stop event
    cudaEventRecord(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
#ifdef DEBUG
    printf("ARCTANG kernel execution time: %f ms\n", milliseconds);
#endif // DEBUG
    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
#endif // TIME_DEBUG

    cudaFree(d_In_filter);
    cudaFree(d_Q_filter);


#ifdef TIME_DEBUG
    // Record start event
    milliseconds = 0;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
#endif // TIME_DEBUG
    CUDA_CHECK(cudaMalloc(&d_unPhiWrapped, data_size));

    unwrapSpatial_kernel << <block_size, lThreadsPerBlock >> > (d_phiWrapped,
        d_unPhiWrapped,
        segmentNumber,
        N);
    cudaDeviceSynchronize();
#ifdef TIME_DEBUG
    // Record stop event
    cudaEventRecord(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
#ifdef DEBUG
    printf("Spatial unwrapp kernel execution time: %f ms\n", milliseconds);
#endif // DEBUG
    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
#endif // TIME_DEBUG

    cudaFree(d_phiWrapped);

    // Step 4: Compute spatial difference
    double tstep = 1 / params->sampleRate;
    size_t gaugeLength = round(1.5 * params->pulseWidth / tstep);

    CUDA_CHECK(cudaMalloc(&d_dPhiMatrixSDiffTUn, data_size));
#ifdef TIME_DEBUG
    // Record start event
    milliseconds = 0;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
#endif // TIME_DEBUG
    computeSpatialDiff_kernel << <block_size, lThreadsPerBlock >> > (d_unPhiWrapped,
        d_dPhiMatrixSDiffTUn,
        segmentNumber,
        N,
        gaugeLength);
    cudaDeviceSynchronize();
#ifdef TIME_DEBUG
    // Record stop event
    cudaEventRecord(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
#ifdef DEBUG
    printf("Differences kernel execution time: %f ms\n", milliseconds);
#endif // DEBUG
    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
#endif // TIME_DEBUG

    cudaFree(d_unPhiWrapped);

    // Step 4: Compute temporal unwrapping
    CUDA_CHECK(cudaMalloc(&dPhiMatrixSDiffTUnwrapped, data_size));

    //// Configure kernel launch parameters
    int blockSize = 256;  // Threads per block
    int gridSize = (segmentNumber + blockSize - 1) / blockSize;  // Number of blocks
#ifdef TIME_DEBUG
    // Record start event
    milliseconds = 0;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
#endif // TIME_DEBUG
    // Launch kernel
    unwrapTemporalKernel << <gridSize, blockSize >> > (dPhiMatrixSDiffTUnwrapped, d_dPhiMatrixSDiffTUn, segmentNumber, N);

    cudaDeviceSynchronize();
#ifdef TIME_DEBUG
    // Record stop event
    cudaEventRecord(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
#ifdef DEBUG
    printf("Temporal unwrapp kernel execution time: %f ms\n", milliseconds);
#endif // DEBUG
    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
#endif // TIME_DEBUG

    cudaFree(d_dPhiMatrixSDiffTUn);

    double* receba = (double*)malloc(data_size);
    memset(receba, 0, data_size);

    cudaMemcpy(receba, dPhiMatrixSDiffTUnwrapped, data_size, cudaMemcpyDeviceToHost);
    cudaFree(dPhiMatrixSDiffTUnwrapped);

#ifdef WRITE_RESULT
    int result = write_matrix_to_mat("output_demod_test.mat",
        "cut_matrix",
        receba,
        segmentNumber,
        N);
#endif // WRITE_RESULT

    // Create results structure
    Results* results = new Results;
    results->phaseSignal = receba;
    results->segmentNumber = segmentNumber;
    results->points_phase = N - gaugeLength;

    // Cleanup device memory
    free(receba);

    std::cout << "DAS processing completed successfully!" << std::endl;
    return results;
}

/**
 * @brief Free data from main structure
 *
 * This function clear all data inside the structure
 *
 * @param   Results*: structure to be clean.
 */
static void free_results(Results* results) {
    if (results) {
        delete[] results->DataStrain;
        delete[] results->phaseSignal;
        delete[] results->time;
        delete[] results->distancePhase;
        delete results;
    }
}

#pragma endregion

#pragma region Auxiliary functions

/**
 * @brief Experiment constants definition
 *
 * This function sets values defined for the experiment.
 *
 * @param   params: structed to be filled,
 * @param   sr: sampling rate of DAQ board,
 * @param   pw: pulse witdth used to travel in fiber,
 * @param   rr: frequency of pulse,
 * @param   df: AOM frequency shift.
 */
void init_processing_params(ProcessingParams* params,
    double sr,
    double pw,
    double rr,
    double df) {
    params->sampleRate = sr;
    params->pulseWidth = pw;
    params->repRate = rr;
    params->Df = df;
    params->nu = 3e8 / 1.4682;
    params->f0 = params->nu / 1550e-9;
    params->lambda = 1550e-9;
    params->refractiveIndex = 1.4682;
    params->ksi = 0.78;
}

#pragma endregion

#pragma region Filter FIR

/**
 * @brief Generate Low Pass filter coeficients
 *
 * Having a cutoff frequency, this function generates a 6th order
 * coeficients for filter low pass.
 *
 * @param   afCarrierSin: Cutoff frequency in hertz
 */
void gen_low_pass_coeffs(double cutoff)
{
    af_fir_low_pass = (float*)malloc(sizeof(float) * num_cofficients);

    // Normalized cutoff frequency (0 to 0.5, where 0.5 is Nyquist)
    float fc = cutoff;

    // Generate sinc function (ideal low-pass filter)
    for (int i = 0; i < num_cofficients; i++) {
        int n = i - num_cofficients / 2;
        if (n == 0) {
            af_fir_low_pass[i] = 2.0f * fc;  // Avoid division by zero
        }
        else {
            af_fir_low_pass[i] = sin(2.0f * 3.14159f * fc * n) / (3.14159f * n);
        }
    }

    // Apply Hamming window to reduce ringing
    for (int i = 0; i < num_cofficients; i++) {
        float window = 0.54f - 0.46f * cos(2.0f * 3.14159f * i / (num_cofficients - 1));
        af_fir_low_pass[i] *= window;
    }

    // Normalize coefficients to maintain unity gain at DC
    float sum = 0.0f;
    for (int i = 0; i < num_cofficients; i++) {
        sum += af_fir_low_pass[i];
    }
    for (int i = 0; i < num_cofficients; i++) {
        af_fir_low_pass[i] /= sum;
    }

#ifdef DEBUG
    printf("Coefficient generator for filter FIR\n");
    for (int i = 0; i < num_cofficients; i++)
        printf("    Coefficient %d: %f\n", i, af_fir_low_pass[i]);
#endif
}

#pragma endregion

#pragma region MAT file write

// Function to write matrix to .mat file
int write_matrix_to_mat(const char* filename,
    const char* varname,
    double* matrix,
    int rows,
    int cols) {
    MATFile* pmat;
    mxArray* pa;

    printf("Creating file %s...\n", filename);

    // Open MAT-file for writing
    pmat = matOpen(filename, "w");
    if (pmat == NULL) {
        printf("Error creating file %s\n", filename);
        return -1;
    }

    // Create mxArray for the double matrix
    pa = mxCreateDoubleMatrix(rows, cols, mxREAL);
    if (pa == NULL) {
        printf("Error creating mxArray\n");
        matClose(pmat);
        return -1;
    }

    // Copy data from C array to mxArray
    memcpy(mxGetPr(pa), matrix, rows * cols * sizeof(double));

    // Write the mxArray to the MAT-file
    int status = matPutVariable(pmat, varname, pa);
    if (status != 0) {
        printf("Error writing variable %s to file\n", varname);
        mxDestroyArray(pa);
        matClose(pmat);
        return -1;
    }

    // Clean up
    mxDestroyArray(pa);

    if (matClose(pmat) != 0) {
        printf("Error closing file %s\n", filename);
        return -1;
    }

    printf("Successfully wrote variable '%s' (%dx%d) to %s\n",
        varname, rows, cols, filename);
    return 0;
}

#pragma endregion