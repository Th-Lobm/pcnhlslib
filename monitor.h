#ifndef MONITOR_H__
#define MONITOR_H__

#include <array>
#include "util.h"
#include "hls_stream.h"

#if !defined(__HLS_COSIM__)
    #include <highfive/highfive.hpp>
    #include <vector>
    #include <fstream>
    #include <string>
#endif

using std::array;

template<typename T,
         int F,
         int PAR,
         int II>
void monitor(hls::stream<array<T,F>> inputStream[PAR],
             hls::stream<array<T,F>> outputStream[PAR],
             std::string name) {
    std::vector<std::vector<std::vector<int32_t>>> slice(1, vector<vector<int32_t>>(II*PAR, vector<int32_t>(F, 0)));

    //printf("Monitor %s\n", name.c_str());
    for(int ii = 0; ii < II; ii++) {
        for(int p = 0; p < PAR; p++) {
            array<T,F> data;
            inputStream[p] >> data;
            outputStream[p] << data;
            for(int f = F-1; f >= 0; f--) {
                printf("%d ",data[f].range(T::width-1,0).to_int());
                printf("%f ",static_cast<double>(data[f]));
                slice[0][ii*PAR+p][f] = data[f].range(T::width-1,0).to_int();
            }
        }
    }

    std::string path = std::string(name) + std::string(".h5");
    std::ifstream file(path);
    if (!file.good()) {
        HighFive::File file(path, HighFive::File::ReadWrite | HighFive::File::Create | HighFive::File::Truncate);
        HighFive::DataSpace dataspace = HighFive::DataSpace({1, II*PAR, F}, {HighFive::DataSpace::UNLIMITED, II*PAR, F});
        HighFive::DataSetCreateProps props;
        props.add(HighFive::Chunking(std::vector<hsize_t>{1, II*PAR, F}));
        HighFive::DataSet dataset = file.createDataSet<int32_t>(name, dataspace,props);
        dataset.select({0, 0, 0}, {1, II*PAR, F}).write(slice);
    } else {
        HighFive::File file(path, HighFive::File::ReadWrite);
        auto dataset = file.getDataSet(name);
        auto size = dataset.getSpace().getDimensions();
        dataset.resize({size[0]+1 ,II*PAR, F});
        dataset.select({size[0], 0, 0}, {1, II*PAR, F}).write(slice);
    }
}

template<typename T,
         int F,
         int PAR,
         int II>
void monitor_float(hls::stream<array<T,F>> inputStream[PAR],
             hls::stream<array<T,F>> outputStream[PAR],
             std::string name) {
    std::vector<std::vector<std::vector<double>>> slice(1, vector<vector<double>>(II*PAR, vector<double>(F, 0)));

    //printf("Monitor %s\n", name.c_str());
    for(int ii = 0; ii < II; ii++) {
        for(int p = 0; p < PAR; p++) {
            array<T,F> data;
            inputStream[p] >> data;
            outputStream[p] << data;
            for(int f = F-1; f >= 0; f--) {
                slice[0][ii*PAR+p][f] = static_cast<double>(data[f]);
            }
        }
    }

    std::string path = std::string(name) + std::string(".h5");
    std::ifstream file(path);
    if (!file.good()) {
        HighFive::File file(path, HighFive::File::ReadWrite | HighFive::File::Create | HighFive::File::Truncate);
        HighFive::DataSpace dataspace = HighFive::DataSpace({1, II*PAR, F}, {HighFive::DataSpace::UNLIMITED, II*PAR, F});
        HighFive::DataSetCreateProps props;
        props.add(HighFive::Chunking(std::vector<hsize_t>{1, II*PAR, F}));
        HighFive::DataSet dataset = file.createDataSet<double>(name, dataspace,props);
        dataset.select({0, 0, 0}, {1, II*PAR, F}).write(slice);
    } else {
        HighFive::File file(path, HighFive::File::ReadWrite);
        auto dataset = file.getDataSet(name);
        auto size = dataset.getSpace().getDimensions();
        dataset.resize({size[0]+1 ,II*PAR, F});
        dataset.select({size[0], 0, 0}, {1, II*PAR, F}).write(slice);
    }
}

template<typename T,
         int F>
void simple_monitor_float(hls::stream<array<T,F>> &inputStream,
                         hls::stream<array<T,F>> &outputStream,
                         std::string name) {
    #pragma HLS pipeline II=1 style=frp
    
    array<T,F> data;
    inputStream >> data;
    outputStream << data;
    
#if !defined(__HLS_COSIM__)
    std::vector<std::vector<std::vector<double>>> slice(1, std::vector<std::vector<double>>(1, std::vector<double>(F, 0)));
    
    for(int f = 0; f < F; f++) {
        slice[0][0][f] = static_cast<double>(data[f]);
    }

    std::string path = std::string(name) + std::string(".h5");
    std::ifstream file(path);
    if (!file.good()) {
        HighFive::File file(path, HighFive::File::ReadWrite | HighFive::File::Create | HighFive::File::Truncate);
        HighFive::DataSpace dataspace = HighFive::DataSpace({1, 1, F}, {HighFive::DataSpace::UNLIMITED, 1, F});
        HighFive::DataSetCreateProps props;
        props.add(HighFive::Chunking(std::vector<hsize_t>{1, 1, F}));
        HighFive::DataSet dataset = file.createDataSet<double>(name, dataspace, props);
        dataset.select({0, 0, 0}, {1, 1, F}).write(slice);
    } else {
        HighFive::File file(path, HighFive::File::ReadWrite);
        auto dataset = file.getDataSet(name);
        auto size = dataset.getSpace().getDimensions();
        dataset.resize({size[0]+1, 1, F});
        dataset.select({size[0], 0, 0}, {1, 1, F}).write(slice);
    }
#endif
}

template<typename T>
void simple_monitor_float(hls::stream<T> &inputStream,
                         hls::stream<T> &outputStream,
                         std::string name) {
    #pragma HLS pipeline II=1 style=frp
    
    T data;
    inputStream >> data;
    outputStream << data;
    
#if !defined(__HLS_COSIM__)
    std::vector<std::vector<std::vector<double>>> slice(1, std::vector<std::vector<double>>(1, std::vector<double>(1, 0)));
    
    slice[0][0][0] = static_cast<double>(data);

    std::string path = std::string(name) + std::string(".h5");
    std::ifstream file(path);
    if (!file.good()) {
        HighFive::File file(path, HighFive::File::ReadWrite | HighFive::File::Create | HighFive::File::Truncate);
        HighFive::DataSpace dataspace = HighFive::DataSpace({1, 1, 1}, {HighFive::DataSpace::UNLIMITED, 1, 1});
        HighFive::DataSetCreateProps props;
        props.add(HighFive::Chunking(std::vector<hsize_t>{1, 1, 1}));
        HighFive::DataSet dataset = file.createDataSet<double>(name, dataspace, props);
        dataset.select({0, 0, 0}, {1, 1, 1}).write(slice);
    } else {
        HighFive::File file(path, HighFive::File::ReadWrite);
        auto dataset = file.getDataSet(name);
        auto size = dataset.getSpace().getDimensions();
        dataset.resize({size[0]+1, 1, 1});
        dataset.select({size[0], 0, 0}, {1, 1, 1}).write(slice);
    }
#endif
}

template<typename T>
void simple_monitor_bit(hls::stream<T> &inputStream,
                        hls::stream<T> &outputStream,
                        std::string name) {
    #pragma HLS pipeline II=1 style=frp
    
    T data;
    inputStream >> data;
    outputStream << data;
    
#if !defined(__HLS_COSIM__)
    // Extract individual bits and save as booleans
    const int N = T::width;  // Get the width of the ap_uint type
    std::vector<std::vector<std::vector<bool>>> slice(1, std::vector<std::vector<bool>>(1, std::vector<bool>(N, false)));
    
    for(int i = 0; i < N; i++) {
        slice[0][0][i] = data.test(i);  // Extract bit i using test() method
    }

    std::string path = std::string(name) + std::string(".h5");
    std::ifstream file(path);
    if (!file.good()) {
        HighFive::File file(path, HighFive::File::ReadWrite | HighFive::File::Create | HighFive::File::Truncate);
        HighFive::DataSpace dataspace = HighFive::DataSpace({1, 1, N}, {HighFive::DataSpace::UNLIMITED, 1, N});
        HighFive::DataSetCreateProps props;
        props.add(HighFive::Chunking(std::vector<hsize_t>{1, 1, N}));
        HighFive::DataSet dataset = file.createDataSet<bool>(name, dataspace, props);
        dataset.select({0, 0, 0}, {1, 1, N}).write(slice);
    } else {
        HighFive::File file(path, HighFive::File::ReadWrite);
        auto dataset = file.getDataSet(name);
        auto size = dataset.getSpace().getDimensions();
        dataset.resize({size[0]+1, 1, N});
        dataset.select({size[0], 0, 0}, {1, 1, N}).write(slice);
    }
#endif
}

template<typename T,
         int F>
void simple_monitor_bit_array(hls::stream<array<T,F>> &inputStream,
                              hls::stream<array<T,F>> &outputStream,
                              std::string name) {
    #pragma HLS pipeline II=1 style=frp
    
    array<T,F> data;
    inputStream >> data;
    outputStream << data;
    
#if !defined(__HLS_COSIM__)
    // Extract individual bits from each element in the array
    const int N = T::width;  // Get the width of the ap_uint type
    std::vector<std::vector<std::vector<bool>>> slice(1, std::vector<std::vector<bool>>(F, std::vector<bool>(N, false)));
    
    for(int f = 0; f < F; f++) {
        for(int i = 0; i < N; i++) {
            slice[0][f][i] = data[f].test(i);  // Extract bit i from element f
        }
    }

    std::string path = std::string(name) + std::string(".h5");
    std::ifstream file(path);
    if (!file.good()) {
        HighFive::File file(path, HighFive::File::ReadWrite | HighFive::File::Create | HighFive::File::Truncate);
        HighFive::DataSpace dataspace = HighFive::DataSpace({1, F, N}, {HighFive::DataSpace::UNLIMITED, F, N});
        HighFive::DataSetCreateProps props;
        props.add(HighFive::Chunking(std::vector<hsize_t>{1, F, N}));
        HighFive::DataSet dataset = file.createDataSet<bool>(name, dataspace, props);
        dataset.select({0, 0, 0}, {1, F, N}).write(slice);
    } else {
        HighFive::File file(path, HighFive::File::ReadWrite);
        auto dataset = file.getDataSet(name);
        auto size = dataset.getSpace().getDimensions();
        dataset.resize({size[0]+1, F, N});
        dataset.select({size[0], 0, 0}, {1, F, N}).write(slice);
    }
#endif
}

template<typename T,
         int F,
         int N>
void monitor_array_float(array<T,F> inputArray[N],
                        std::string name) {
#if !defined(__HLS_COSIM__)
    std::vector<std::vector<std::vector<double>>> slice(1, std::vector<std::vector<double>>(N, std::vector<double>(F, 0)));
    
    for(int n = 0; n < N; n++) {
        for(int f = 0; f < F; f++) {
            slice[0][n][f] = static_cast<double>(inputArray[n][f]);
        }
    }

    std::string path = std::string(name) + std::string(".h5");
    std::ifstream file(path);
    if (!file.good()) {
        HighFive::File file(path, HighFive::File::ReadWrite | HighFive::File::Create | HighFive::File::Truncate);
        HighFive::DataSpace dataspace = HighFive::DataSpace({1, N, F}, {HighFive::DataSpace::UNLIMITED, N, F});
        HighFive::DataSetCreateProps props;
        props.add(HighFive::Chunking(std::vector<hsize_t>{1, N, F}));
        HighFive::DataSet dataset = file.createDataSet<double>(name, dataspace, props);
        dataset.select({0, 0, 0}, {1, N, F}).write(slice);
    } else {
        HighFive::File file(path, HighFive::File::ReadWrite);
        auto dataset = file.getDataSet(name);
        auto size = dataset.getSpace().getDimensions();
        dataset.resize({size[0]+1, N, F});
        dataset.select({size[0], 0, 0}, {1, N, F}).write(slice);
    }
#endif
}

template<typename T,
         int F,
         int PAR,
         int N_DIV_K,
         int II>
void monitor_parallel(hls::stream<array<T,F>> inputStream[PAR][N_DIV_K],
                     hls::stream<array<T,F>> outputStream[PAR][N_DIV_K],
                     std::string name) {
    std::vector<std::vector<std::vector<double>>> slice(1, vector<vector<double>>(II*PAR*N_DIV_K, vector<double>(F, 0)));

    //printf("Monitor %s [PAR][N/K] = [%d][%d]\n", name.c_str(), PAR, N_DIV_K);
    for(int ii = 0; ii < II; ii++) {
        for(int p = 0; p < PAR; p++) {
            for(int nk = 0; nk < N_DIV_K; nk++) {
                array<T,F> data;
                inputStream[p][nk] >> data;
                outputStream[p][nk] << data;
                for(int f = F-1; f >= 0; f--) {
                    //printf("%02x",data[f].range(T::width-1,0).to_int());
                    slice[0][ii*PAR*N_DIV_K + p*N_DIV_K + nk][f] = static_cast<double>(data[f]);
                }
                //printf(" ");
            }
            //printf("\n");
        }
    }

    std::string path = std::string(name) + std::string(".h5");
    std::ifstream file(path);
    if (!file.good()) {
        HighFive::File file(path, HighFive::File::ReadWrite | HighFive::File::Create | HighFive::File::Truncate);
        HighFive::DataSpace dataspace = HighFive::DataSpace({1, II*PAR*N_DIV_K, F}, {HighFive::DataSpace::UNLIMITED, II*PAR*N_DIV_K, F});
        HighFive::DataSetCreateProps props;
        props.add(HighFive::Chunking(std::vector<hsize_t>{1, II*PAR*N_DIV_K, F}));
        HighFive::DataSet dataset = file.createDataSet<double>(name, dataspace,props);
        dataset.select({0, 0, 0}, {1, II*PAR*N_DIV_K, F}).write(slice);
    } else {
        HighFive::File file(path, HighFive::File::ReadWrite);
        auto dataset = file.getDataSet(name);
        auto size = dataset.getSpace().getDimensions();
        dataset.resize({size[0]+1 ,II*PAR*N_DIV_K, F});
        dataset.select({size[0], 0, 0}, {1, II*PAR*N_DIV_K, F}).write(slice);
    }
}

#endif
