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
 * @date 2026-05-04
 * @version 1.1.0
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
//#define WRITE_IN
//#define WRITE_Q
//#define WRITE_FILTER_IN
//#define WRITE_FILTER_Q
//#define WRITE_ARCTG
//#define WRITE_UNWRAP_SPATIAL
//#define WRITE_DIFFS
//#define WRITE_UNWRAP_TEMP
#define WRITE_RESULT

#define TIME_DEBUG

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
const char* file = "C:\\GEMINI\\CLIENTS\\UTFPR\\SOFTWARE\\RAW_DATA\\output_500.mat";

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

/** @brief Maximum number of clients the server can handle. */
float* af_fir_low_pass = NULL;

#pragma endregion

/**
* @defgroup Function prototypes
* @brief Local functions used in main program
*/
#pragma region Function definitions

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
static void process_das_data(double* dados_matrix,
    int segmentNumber,
    int N);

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
        phiWrapped[idx] = atan2(Q[idx], In[idx]);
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

__global__ void reverseKernel(double* d_output, const double* d_input, int size) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    /*
    
    if (idx < size) {
        // Map the current thread index to the reversed position
        int reversed_idx = size - 1 - idx;
        d_output[reversed_idx] = d_input[idx];
    }

    *

    /**/if (idx < size) {
        // Reverse the elements: index i in destination gets element (size-1-i) from source
        d_output[idx] = d_input[size - 1 - idx];
    }
}



#pragma endregion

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
 * Processes Distributed Acoustic Sensing (DAS) data using GPU acceleration (CUDA).
 *
 * This function implements a complete DAS signal processing pipeline that converts
 * raw optical backscatter data into meaningful strain measurements. The pipeline
 * performs:
 *
 * 1. IQ Demodulation: Down-converts acoustic signals using quadrature detection
 * 2. Zero-phase Filtering: Forward-backward FIR filtering (eliminates phase distortion)
 * 3. Phase Extraction: Computes instantaneous phase via atan2(Q/I)
 * 4. Spatial Unwrapping: Removes 2π discontinuities along fiber length
 * 5. Spatial Differentiation: Computes strain from phase differences (gauge length)
 * 6. Temporal Unwrapping: Removes temporal phase jumps
 *
 * @param dados_matrix      Input raw DAS data matrix [segmentNumber x N] (host memory)
 * @param segmentNumber     Number of temporal segments (slow-time dimension)
 * @param N                 Number of spatial samples per segment (fast-time dimension)
 *
 * @note Memory layout: Row-major order with dimensions (segmentNumber, N)
 * @note All GPU operations are synchronous with CUDA_CHECK error handling
 *
 * @global dependencies (external variables used):
 *   - lThreadsPerBlock: Threads per CUDA block (typically 256)
 *   - cutoff_frequency: Low-pass filter cutoff (Hz)
 *   - sampleRate: Signal sampling rate (Hz)
 *   - Df: Frequency shift for carrier generation (Hz)
 *   - pulseWidth: Optical pulse width (used for gauge length calculation)
 *   - num_cofficients: Number of FIR filter coefficients
 *   - af_fir_low_pass: Precomputed low-pass filter coefficients
 *   - rows, cols: Output dimensions (used in debug write functions)
 *
 * @warning Assumes device memory is sufficient for all allocations
 * @warning No return value - errors handled via CUDA_CHECK (likely exits on failure)
 */

static void process_das_data(double* dados_matrix,
    int segmentNumber,
    int N) {

    // ===== TIMING EVENTS (Optional profiling) =====
    // CUDA events for precise GPU kernel timing (millisecond resolution)
    cudaEvent_t start, stop;

    // ===== DEVICE POINTERS (GPU memory) =====
    double* d_dados = NULL;           // Raw input data
    double* d_In = NULL;              // In-phase component
    double* d_Q = NULL;               // Quadrature component
    double* d_In_filter = NULL;       // Filtered In-phase
    double* d_Q_filter = NULL;        // Filtered Quadrature
    double* d_phiWrapped = NULL;      // Wrapped phase [-π, π]
    double* d_unPhiWrapped = NULL;    // Spatially unwrapped phase
    double* d_dPhiMatrixSDiffTUn = NULL;   // Spatial derivative (strain proxy)
    double* dPhiMatrixSDiffTUnwrapped = NULL; // Temporally unwrapped result

    float* d_coeffs = NULL;           // Filter coefficients (single-precision)
    float* d_sin = NULL;              // Sine carrier signals
    float* d_cos = NULL;              // Cosine carrier signals

    float milliseconds = 0;           // Kernel execution time

    // ===== DIMENSION CALCULATIONS =====
    size_t total_elements = segmentNumber * N;
    size_t data_size = total_elements * sizeof(double);
    size_t block_size = total_elements / lThreadsPerBlock;

    //  Generate filter coefficients (CPU side)
    gen_low_pass_coeffs(cutoff_frequency);

    // ===== DEVICE MEMORY ALLOCATION =====
    // Allocate all necessary GPU buffers
    CUDA_CHECK(cudaMalloc(&d_sin, segmentNumber * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cos, segmentNumber * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_coeffs, num_cofficients * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dados, data_size));
    CUDA_CHECK(cudaMalloc(&d_In, data_size));
    CUDA_CHECK(cudaMalloc(&d_Q, data_size));

    // ===== DATA TRANSFER HOST->DEVICE =====
    // Copy input matrix and precomputed filter coefficients to GPU
    CUDA_CHECK(cudaMemcpy(d_dados, dados_matrix, data_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_coeffs, af_fir_low_pass, num_cofficients * sizeof(float), cudaMemcpyHostToDevice));

    // ===== STEP 1: CARRIER GENERATION =====
    // Generates quadrature carriers: sin(2π·Df·t) and cos(2π·Df·t)
    // Used for mixing with raw DAS signal (down-conversion to baseband)
#ifdef TIME_DEBUG
    milliseconds = 0;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
#endif // TIME_DEBUG

    block_size = segmentNumber / lThreadsPerBlock;
    gen_carriers_kernel << <block_size, lThreadsPerBlock >> > (d_sin,
        d_cos,
        sampleRate,
        Df);

    CUDA_CHECK(cudaDeviceSynchronize());

#ifdef TIME_DEBUG
    cudaEventRecord(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
#ifdef DEBUG
    printf("GEN CARRIERS kernel execution time: %f ms\n", milliseconds);
#endif // DEBUG
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
#endif // TIME_DEBUG

    // ===== STEP 2: IQ DEMODULATION =====
    // Computes: I = data * cos(2π·Df·t), Q = data * sin(2π·Df·t)
    // Separates amplitude and phase information from modulated carrier
#ifdef TIME_DEBUG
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

#ifdef TIME_DEBUG
    milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
#ifdef DEBUG
    printf("Compute IQ Kernel execution time: %f ms\n", milliseconds);
#endif // DEBUG
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
#endif // TIME_DEBUG

    // Free carrier signals and raw data (no longer needed)
    cudaFree(d_sin);
    cudaFree(d_cos);
    cudaFree(d_dados);

    // ===== DEBUG OUTPUT: Save I component =====
#ifdef WRITE_IN
    double* d_In_buff = (double*)malloc(data_size);
    cudaMemcpy(d_In_buff, d_In, data_size, cudaMemcpyDeviceToHost);
    write_matrix_to_mat("output_remote_in.mat",
        "cut_matrix",
        d_In_buff,
        rows,
        cols);
    free(d_In_buff);
    return;  // Early exit for debugging
#endif // WRITE_IN

    // ===== DEBUG OUTPUT: Save Q component =====
#ifdef WRITE_Q
    double* d_Q_buff = (double*)malloc(data_size);
    cudaMemcpy(d_Q_buff, d_Q, data_size, cudaMemcpyDeviceToHost);
    write_matrix_to_mat("output_remote_q.mat",
        "cut_matrix",
        d_Q_buff,
        rows,
        cols);
    free(d_Q_buff);
    return;  // Early exit for debugging
#endif // WRITE_Q

    // ===== STEP 3: ZERO-PHASE FILTERING (IN-PHASE) =====
    // Forward-backward filtering using a low-pass FIR filter
    // Eliminates high-frequency noise while preserving phase information
    CUDA_CHECK(cudaMalloc(&d_In_filter, data_size));

#ifdef TIME_DEBUG
    auto start_cpu = std::chrono::high_resolution_clock::now();
#endif // TIME_DEBUG

    // Forward pass (causal filter)
    simple_filter << <block_size, lThreadsPerBlock >> > (d_In,
        d_In_filter,
        d_coeffs,
        total_elements,
        num_cofficients);
    cudaDeviceSynchronize();

    // Reverse data order (for backward filtering)
    reverseKernel << <block_size, lThreadsPerBlock >> > (d_In,
        d_In_filter,
        total_elements);
    cudaDeviceSynchronize();

    // Backward pass (anti-causal filter)
    simple_filter << <block_size, lThreadsPerBlock >> > (d_In,
        d_In_filter,
        d_coeffs,
        total_elements,
        num_cofficients);
    cudaDeviceSynchronize();

    // Reverse back to original order (zero-phase result)
    reverseKernel << <block_size, lThreadsPerBlock >> > (d_In,
        d_In_filter,
        total_elements);
    cudaDeviceSynchronize();

    cudaFree(d_In_filter);

#ifdef TIME_DEBUG
    auto end_cpu = std::chrono::high_resolution_clock::now();
    auto duration_cpu = std::chrono::duration_cast<std::chrono::microseconds>(end_cpu - start_cpu);
#ifdef DEBUG
    printf("Filter IN Kernel execution time: %f ms\n", duration_cpu.count() / 1000.0);
#endif // DEBUG
#endif // TIME_DEBUG

    // ===== DEBUG OUTPUT: Save filtered I component =====
#ifdef WRITE_FILTER_IN
    double* d_In_Filter_buff = (double*)malloc(data_size);
    cudaMemcpy(d_In_Filter_buff, d_In, data_size, cudaMemcpyDeviceToHost);
    write_matrix_to_mat("output_remote_in_filter.mat",
        "cut_matrix",
        d_In_Filter_buff,
        rows,
        cols);
    free(d_In_Filter_buff);
    return;  // Early exit for debugging
#endif // WRITE_FILTER_IN

    // ===== STEP 4: ZERO-PHASE FILTERING (QUADRATURE) =====
    // Apply same filtering process to Q component (identical to I)
    CUDA_CHECK(cudaMalloc(&d_Q_filter, data_size));

#ifdef TIME_DEBUG
    start_cpu = std::chrono::high_resolution_clock::now();
#endif // TIME_DEBUG

    simple_filter << <block_size, lThreadsPerBlock >> > (d_Q,
        d_Q_filter,
        d_coeffs,
        total_elements,
        num_cofficients);
    cudaDeviceSynchronize();

    reverseKernel << <block_size, lThreadsPerBlock >> > (d_Q,
        d_Q_filter,
        total_elements);
    cudaDeviceSynchronize();

    simple_filter << <block_size, lThreadsPerBlock >> > (d_Q,
        d_Q_filter,
        d_coeffs,
        total_elements,
        num_cofficients);
    cudaDeviceSynchronize();

    reverseKernel << <block_size, lThreadsPerBlock >> > (d_Q,
        d_Q_filter,
        total_elements);
    cudaDeviceSynchronize();

    cudaFree(d_Q_filter);

#ifdef TIME_DEBUG
    end_cpu = std::chrono::high_resolution_clock::now();
    duration_cpu = std::chrono::duration_cast<std::chrono::microseconds>(end_cpu - start_cpu);
#ifdef DEBUG
    printf("Filter Q Kernel execution time: %f ms\n", duration_cpu.count() / 1000.0);
#endif // DEBUG
#endif // TIME_DEBUG

    // ===== DEBUG OUTPUT: Save filtered Q component =====
#ifdef WRITE_FILTER_Q
    double* d_Q_Filter_buff = (double*)malloc(data_size);
    cudaMemcpy(d_Q_Filter_buff, d_Q, data_size, cudaMemcpyDeviceToHost);
    write_matrix_to_mat("output_remote_q_filter.mat",
        "cut_matrix",
        d_Q_Filter_buff,
        rows,
        cols);
    free(d_Q_Filter_buff);
    return;  // Early exit for debugging
#endif // WRITE_FILTER_Q

    // ===== STEP 5: PHASE EXTRACTION (ARCTANGENT) =====
    // Computes φ = atan2(Q, I) -> wrapped phase in range [-π, π]
    CUDA_CHECK(cudaMalloc(&d_phiWrapped, data_size));

#ifdef TIME_DEBUG
    milliseconds = 0;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
#endif // TIME_DEBUG

    angle_kernel << <block_size, lThreadsPerBlock >> > (d_In,
        d_Q,
        d_phiWrapped,
        total_elements);
    cudaDeviceSynchronize();

#ifdef TIME_DEBUG
    cudaEventRecord(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
#ifdef DEBUG
    printf("ARCTANG kernel execution time: %f ms\n", milliseconds);
#endif // DEBUG
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
#endif // TIME_DEBUG

    // Free I/Q buffers (no longer needed after phase extraction)
    cudaFree(d_In);
    cudaFree(d_Q);

    // ===== DEBUG OUTPUT: Save wrapped phase =====
#ifdef WRITE_ARCTG
    double* d_arctg_buff = (double*)malloc(data_size);
    cudaMemcpy(d_arctg_buff, d_phiWrapped, data_size, cudaMemcpyDeviceToHost);
    write_matrix_to_mat("output_remote_arctg.mat",
        "cut_matrix",
        d_arctg_buff,
        rows,
        cols);
    free(d_arctg_buff);
    return;  // Early exit for debugging
#endif // WRITE_ARCTG

    // ===== STEP 6: SPATIAL UNWRAPPING =====
    // Removes 2π discontinuities along the fiber length dimension
    // (assumes phase changes between adjacent samples < π)
#ifdef TIME_DEBUG
    milliseconds = 0;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
#endif // TIME_DEBUG

    CUDA_CHECK(cudaMalloc(&d_unPhiWrapped, data_size));

    unwrapSpatial_kernel << <block_size, lThreadsPerBlock >> > (
        d_phiWrapped,
        d_unPhiWrapped,
        segmentNumber,
        N);
    cudaDeviceSynchronize();

#ifdef TIME_DEBUG
    cudaEventRecord(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
#ifdef DEBUG
    printf("Spatial unwrapp kernel execution time: %f ms\n", milliseconds);
#endif // DEBUG
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
#endif // TIME_DEBUG

    cudaFree(d_phiWrapped);

    // ===== DEBUG OUTPUT: Save spatially unwrapped phase =====
#ifdef WRITE_UNWRAP_SPATIAL
    double* d_unwrapp_spatial_buff = (double*)malloc(data_size);
    cudaMemcpy(d_unwrapp_spatial_buff, d_unPhiWrapped, data_size, cudaMemcpyDeviceToHost);
    write_matrix_to_mat("output_remote_unwrap_sp.mat",
        "cut_matrix",
        d_unwrapp_spatial_buff,
        rows,
        cols);
    free(d_unwrapp_spatial_buff);
    return;  // Early exit for debugging
#endif // WRITE_UNWRAP_SPATIAL

    // ===== STEP 7: SPATIAL DIFFERENTIATION =====
    // Converts phase to strain using gauge length: ε ∝ Δφ/Δz
    CUDA_CHECK(cudaMalloc(&d_dPhiMatrixSDiffTUn, data_size));

    double tstep = 1 / sampleRate;
    size_t gaugeLength = round(1.5 * pulseWidth / tstep);

#ifdef DEBUG
    printf("Gauge Lenght value : %ld \n", gaugeLength);
#endif // DEBUG

#ifdef TIME_DEBUG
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
    cudaEventRecord(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
#ifdef DEBUG
    printf("Differences kernel execution time: %f ms\n", milliseconds);
#endif // DEBUG
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
#endif // TIME_DEBUG

    cudaFree(d_unPhiWrapped);

    // ===== DEBUG OUTPUT: Save spatial differences =====
#ifdef WRITE_DIFFS
    double* d_diffTUn = (double*)malloc(data_size);
    cudaMemcpy(d_diffTUn, d_dPhiMatrixSDiffTUn, data_size, cudaMemcpyDeviceToHost);
    write_matrix_to_mat("output_remote_rem_diffs.mat",
        "cut_matrix",
        d_diffTUn,
        rows - gaugeLength,  // Note: Output dimensions reduced by gauge length
        cols);
    free(d_diffTUn);
    return;  // Early exit for debugging
#endif // WRITE_UNWRAP_SPATIAL

    // ===== STEP 8: TEMPORAL UNWRAPPING =====
    // Removes 2π phase jumps along the time axis (segments)
    CUDA_CHECK(cudaMalloc(&dPhiMatrixSDiffTUnwrapped, data_size));

    // Configure kernel launch parameters (overwrites previous block_size)
    int blockSize = 256;  // Threads per block
    int gridSize = (segmentNumber + blockSize - 1) / blockSize;  // Blocks for temporal dimension

#ifdef TIME_DEBUG
    milliseconds = 0;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
#endif // TIME_DEBUG

    unwrapTemporalKernel << <gridSize, blockSize >> > (dPhiMatrixSDiffTUnwrapped,
        d_dPhiMatrixSDiffTUn,
        segmentNumber,
        N);
    cudaDeviceSynchronize();

#ifdef TIME_DEBUG
    cudaEventRecord(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
#ifdef DEBUG
    printf("Temporal unwrapp kernel execution time: %f ms\n", milliseconds);
#endif // DEBUG
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
#endif // TIME_DEBUG

    cudaFree(d_dPhiMatrixSDiffTUn);

    // ===== RESULT TRANSFER: Device -> Host =====
    double* receba = (double*)malloc(data_size);
    memset(receba, 0, data_size);
    cudaMemcpy(receba, dPhiMatrixSDiffTUnwrapped, data_size, cudaMemcpyDeviceToHost);
    cudaFree(dPhiMatrixSDiffTUnwrapped);

    // ===== FINAL OUTPUT: Save processed data =====
#ifdef WRITE_RESULT
    int result = write_matrix_to_mat("output_remote_unwrap_temp.mat",
        "cut_matrix",
        receba,
        segmentNumber,
        N);
#endif // WRITE_RESULT

    // Cleanup
    free(receba);

    std::cout << "DAS processing completed successfully!" << std::endl;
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

/**
 * Writes a double matrix to a MATLAB .mat file format
 *
 * This function takes a C double array and saves it as a named variable
 * in a MATLAB binary file (.mat extension), allowing the data to be
 * loaded directly into MATLAB/Octave for analysis or visualization.
 *
 * @param filename  Path to the output .mat file (will be created/overwritten)
 * @param varname   Name of the variable as it will appear in MATLAB workspace
 * @param matrix    Pointer to contiguous double array in row-major order
 * @param rows      Number of rows in the matrix
 * @param cols      Number of columns in the matrix
 * @return          0 on success, -1 on failure (with error message printed)
 *
 * @note Memory layout: The function expects data in row-major (C-style) order,
 *       which MATLAB stores as column-major. However, mxCreateDoubleMatrix and
 *       memcpy handle this correctly because mxGetPr returns a pointer to the
 *       underlying column-major storage. The input matrix is assumed to be
 *       organized as: [row0col0, row0col1, ..., row0colN, row1col0, ...]
 *
 * @warning The function prints error messages to stdout (consider using stderr)
 * @warning No boundary checking on matrix pointer - caller must ensure valid data
 *
 * @dependencies Requires MATLAB's C Matrix API (libmat, libmx) libraries
 *
 * @example
 *     double data[6] = {1,2,3,4,5,6};
 *     write_matrix_to_mat("output.mat", "myMatrix", data, 2, 3);
 *     // Creates output.mat with variable 'myMatrix' = [1 2 3; 4 5 6]
 */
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

/**
 * Main entry point for the DAS (Distributed Acoustic Sensing) data processing application.
 *
 * This function orchestrates the complete workflow:
 * 1. Loads MATLAB .mat file containing sensor data
 * 2. Converts various numeric formats to double precision
 * 3. Processes the DAS data using CUDA (if configured)
 * 4. Optionally writes raw data back to .mat format
 *
 * @return 0 on successful completion, 1 on fatal error
 *
 * Build configurations:
 * - DEBUG: Enables verbose console output and CUDA device info
 * - WRITE_RAW: Skips processing, only writes raw data to output .mat file
 *
 * @dependencies Requires MATLAB C API (libmat, libmx) and CUDA runtime
 *
 * @note Input file path and variable name are defined externally (not shown):
 *       - 'file' : Path to input .mat file
 *       - 'name_data_var' : Name of variable within the .mat file
 */

int main() {

#ifdef DEBUG
    // ===== DEBUG BUILD: Display application information =====
    printf("\nDAS DEMOD TEST\n");
    printf("    Author: Emmanuell Scolimoski\n");
    printf("    Version: 2.0.0\n");
    printf("    Date: 19/03/2026\n");
#endif

#ifdef DEBUG
    // ===== CUDA DEVICE CAPABILITY REPORTING =====
    // Queries and displays hardware specifications for all available GPU devices
    // Useful for kernel launch configuration and performance optimization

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

        // Calculate theoretical maximum blocks (optimal for occupancy tuning)
        int max_blocks = prop.multiProcessorCount * prop.maxBlocksPerMultiProcessor;
        printf("  Theoretical max blocks: %d\n", max_blocks);
    }

    // Loading file .mat - MATLAB generated
    printf("Loading Matlab raw data\n");

#endif // DEBUG

    // Increase CUDA stack size for kernels with deep call stacks or recursion
    // Default is often 1024; 8192 bytes provides more headroom
    cudaDeviceSetLimit(cudaLimitStackSize, 8192);

    //  Locals
    MATFile* pmatFile;      //  File with initial loaded data
    mxArray* pArray;        //  Array with converter .mat data
    size_t totalElements;   //  Total number of elements inside data

    double* matrix;        //  Matrix converted

    // ===== FILE I/O: Load MATLAB binary data =====
    pmatFile = matOpen(file, "r"); // Open data .mat for reading
    if (pmatFile == NULL) {
#ifdef DEBUG
        printf("Error opening file %s\n", file);
#endif // DEBUG
        return 1;
    }

    // Get the Data variable by name
    pArray = matGetVariable(pmatFile, name_data_var);
    if (pArray == NULL) {
#ifdef DEBUG
        printf("%s variable not found\n", name_data_var);
#endif // DEBUG

        matClose(pmatFile);
        return 1;
    }

    // Extract matrix dimensions for later use
    int rows = mxGetM(pArray);   // Number of rows (M)
    int cols = mxGetN(pArray);   // Number of columns (N)
    totalElements = mxGetNumberOfElements(pArray);

    // Allocate local matrix for transpose
    matrix = (double*)malloc(totalElements * sizeof(double));

#ifdef DEBUG
    printf("%s dimensions: %d x %d (%zu elements)\n", name_data_var, rows, cols, totalElements);
    printf("Data type: %s\n", mxGetClassName(pArray));
#endif // DEBUG

    // ===== TYPE CONVERSION: Handle multiple MATLAB numeric formats =====
    // Converts various input types to unified double precision for processing
    // Supports: double, single (float), and int32

    // Transfer data based on type
    if (mxIsDouble(pArray) && !mxIsComplex(pArray)) {
        // Direct copy for double arrays (most efficient path)
        double* matlabData = mxGetPr(pArray);
        memcpy(matrix, matlabData, totalElements * sizeof(double));
#ifdef DEBUG
        printf("Successfully copied double data to local matrix\n");
#endif // DEBUG
    }
    else if (mxIsSingle(pArray) && !mxIsComplex(pArray)) {
        // Convert from single to double precision (float -> double)
        // Lossless conversion that increases precision
        float* matlabData = (float*)mxGetData(pArray);
        for (size_t i = 0; i < totalElements; i++) {
            matrix[i] = (double)matlabData[i];
        }
#ifdef DEBUG
        printf("Converted single precision to double precision\n");
#endif // DEBUG
    }
    else if (mxIsInt32(pArray) && !mxIsComplex(pArray)) {
        // Convert from int32 to double (widens integer to floating point)
        int32_t* matlabData = (int32_t*)mxGetData(pArray);
        for (size_t i = 0; i < totalElements; i++) {
            matrix[i] = (double)matlabData[i];
        }
#ifdef DEBUG
        printf("Converted int32 to double\n");
#endif // DEBUG
    }
    else {
        // Unsupported types: complex numbers, int8, int16, uint variants, etc.
#ifdef DEBUG
        printf("Unsupported data type for %s\n", name_data_var);
#endif // DEBUG

        free(matrix);
        mxDestroyArray(pArray);
        matClose(pmatFile);
        return 1;
    }

    // Clean up MATLAB arrays and close file (data now stored in 'matrix')
    mxDestroyArray(pArray);
    matClose(pmatFile);

#ifdef WRITE_RAW
    // ===== RAW OUTPUT MODE (Debug/Verification) =====
    // When WRITE_RAW is defined, skips DAS processing and simply writes the
    // loaded/converted data to 'output_remote_raw.mat'. Useful for:
    // - Verifying data loading/conversion correctness
    // - Debugging input data issues
    // - Creating test fixtures

    int result = write_matrix_to_mat("output_remote_raw.mat",
        "cut_matrix",
        (double*)matrix,
        rows,
        cols);

    return;  // Early exit - no DAS processing
#endif // WRITE_RAW

    // ===== MAIN PROCESSING: Execute DAS algorithm on GPU =====
    // Core computational kernel that processes the acoustic sensor data
    // (Function definition not shown in this snippet)
    process_das_data(matrix, rows, cols);

    // Cleanup
    free(matrix);

#ifdef DEBUG
    printf("Press any key to exit...\n");
#endif // DEBUG

    getchar();  // Pause console for user to view results

    return 0;
}