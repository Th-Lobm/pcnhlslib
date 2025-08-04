#ifndef CALOCLUSTERNETV4_H__
#define CALOCLUSTERNETV4_H__

#include <array>

#include "hls_stream.h"

#include "gravnetconv.h"
#include "util.h"
#include "dense.h"
#include "multicast.h"
#include "condensation_point_selection.h"
#include "relu.h"
#include "smooth_sigmoid.h"

using std::array;

template<typename T,
         int IN_PAR, 
		 int OUT_PAR, 
		 int II, 
		 int F, 
		 int FORWARD, 
		 int MULTICAST_FIFO_DEPTH>
void multicast_and_forward(hls::stream<array<T,F>> in[IN_PAR], 
	                       hls::stream<array<T,F>,MULTICAST_FIFO_DEPTH> out[OUT_PAR][IN_PAR],
						   hls::stream<array<T,1>> forwardStream[IN_PAR]) {
    for(int ii =0; ii < II; ii++){
        #pragma HLS pipeline II=1 rewind
        for(int i = 0; i < IN_PAR;i++) {
            array<T,F> data;
            in[i] >> data;
            for(int p = 0; p < OUT_PAR; p++) {
                out[p][i] << data;
            }
			array<T,1> forward;
			forward[0] = data[FORWARD];
			forwardStream[i] << forward;
        }
    }
}

template<typename T,
         int N,
         int PAR,
         int II,
         int F,
         int BETA_OFFSET>
void mask_cps(hls::stream<array<T,F>> inputStream[PAR],
              hls::stream<int> &numStream,
              hls::stream<ap_uint<N>> &condensationPointsStream,
              hls::stream<array<T,F>> outputStream[PAR],
              hls::stream<bool> lastStream[PAR]) {
    #pragma HLS pipeline II=II

    int num;
    ap_uint<N> condensationPoints;

    for(int ii = 0; ii < II; ii++) {

        if(ii == 0) {
            numStream >> num;
            condensationPointsStream >> condensationPoints;
        }

        for(int p = 0; p < PAR; p++) {
            #pragma HLS unroll
                array<T,F> data;
                inputStream[p] >> data;
                if(ii*PAR + p  <  num){
                    if (condensationPoints.test(ii*PAR + p)){
                        data[BETA_OFFSET] = -data[BETA_OFFSET];
                    }
                    outputStream[p] << data;
                } else {
	                array<T,F> zeros = {0};
					outputStream[p] << zeros;
				}

                if(ii == II - 1)
                    lastStream[p] << true;
                else
                    lastStream[p] << false;
            }
	}
}

template<
	typename model_input_t,
    typename dense_relu_t,
	typename dense_weight_t,
	typename dense_biases_t,
	typename dense_accum_t,
	typename gravnet_relu_t,
	typename gravnet_weight_t,
	typename gravnet_biases_t,
	typename gravnet_accum_t,
	typename gravnet_coordinate_t,
	typename gravnet_feature_t,
	typename gravnet_distance_t,
	typename gravnet_exponential_t,
	typename gravnet_data_t,
	typename  model_output_t,
    typename cps_beta_t,
	typename cps_distance_t,
	typename cps_identifier_t,
	int MODEL_INPUT_WIDTH,
	int DENSE_1_OUTPUT_WIDTH,
	int DENSE_2_OUTPUT_WIDTH,
	int DENSE_3_OUTPUT_WIDTH,
	int GRAVNET_1_OUTPUT_WIDTH,
	int DENSE_4_OUTPUT_WIDTH,
	int DENSE_5_OUTPUT_WIDTH,
	int DENSE_6_OUTPUT_WIDTH,
	int DENSE_7_OUTPUT_WIDTH,
	int DENSE_8_OUTPUT_WIDTH,
	int DENSE_SCALE_OUTPUT_WIDTH,
	int MODEL_OUTPUT_WIDTH,
	int GRAVNET_1_K,
	int N,
	int PAR,
	int II,
	int BETA_WIDTH,
	int ENERGY_WIDTH,
	int TPOS_WIDTH,
	int SIGNAL_WIDTH,
	int CCORDS_WIDTH,
	int BETA_OFFSET,
    int ENERGY_OFFSET,
	int LUT_SIZE>
void caloclusternetv4(hls::stream<array<model_input_t,  MODEL_INPUT_WIDTH>>  inputStream[PAR],
					  hls::stream<array<model_output_t,  MODEL_OUTPUT_WIDTH>> outputStream[PAR],
					  hls::stream<bool> lastStream[PAR],
					  hls::stream<int> &numStream,
					  cps_beta_t betaThreshold,
					  cps_distance_t isolationThreshold,
					  dense_weight_t dense1Weights[MODEL_INPUT_WIDTH * DENSE_1_OUTPUT_WIDTH],
					  dense_biases_t dense1Biases[DENSE_1_OUTPUT_WIDTH],
					  gravnet_weight_t dense2Weights[DENSE_1_OUTPUT_WIDTH * DENSE_2_OUTPUT_WIDTH],
					  gravnet_biases_t dense2Biases[DENSE_2_OUTPUT_WIDTH],
					  gravnet_weight_t dense3Weights[DENSE_1_OUTPUT_WIDTH * DENSE_3_OUTPUT_WIDTH],
					  gravnet_biases_t dense3Biases[DENSE_3_OUTPUT_WIDTH],
					  gravnet_weight_t dense4Weights[GRAVNET_1_OUTPUT_WIDTH * DENSE_4_OUTPUT_WIDTH],
					  gravnet_biases_t dense4Biases[DENSE_4_OUTPUT_WIDTH],
					  dense_weight_t dense5Weights[DENSE_4_OUTPUT_WIDTH * DENSE_5_OUTPUT_WIDTH],
					  dense_biases_t dense5Biases[DENSE_5_OUTPUT_WIDTH],
					  dense_weight_t dense6Weights[DENSE_5_OUTPUT_WIDTH * DENSE_6_OUTPUT_WIDTH],
					  dense_biases_t dense6Biases[DENSE_6_OUTPUT_WIDTH],
					  dense_biases_t dense7Weights[DENSE_6_OUTPUT_WIDTH * DENSE_7_OUTPUT_WIDTH],
					  dense_weight_t dense7Biases[DENSE_7_OUTPUT_WIDTH],
					  dense_weight_t dense8Weights[(MODEL_INPUT_WIDTH+DENSE_5_OUTPUT_WIDTH+DENSE_7_OUTPUT_WIDTH) * DENSE_8_OUTPUT_WIDTH],
					  dense_biases_t dense8Biases[DENSE_8_OUTPUT_WIDTH],
					  gravnet_weight_t denseScaleWeights[DENSE_SCALE_OUTPUT_WIDTH * MODEL_INPUT_WIDTH],
					  gravnet_biases_t denseScaleBiases[DENSE_SCALE_OUTPUT_WIDTH],
					  gravnet_weight_t tposWeights[DENSE_8_OUTPUT_WIDTH * TPOS_WIDTH],
					  gravnet_biases_t tposBiases[TPOS_WIDTH],
					  gravnet_weight_t ccordsWeights[DENSE_8_OUTPUT_WIDTH * CCORDS_WIDTH],
					  gravnet_biases_t ccordsBiases[CCORDS_WIDTH],
					  gravnet_weight_t betaWeights[DENSE_8_OUTPUT_WIDTH * BETA_WIDTH],
					  gravnet_biases_t betaBiases[BETA_WIDTH],
					  gravnet_weight_t energyWeights[DENSE_8_OUTPUT_WIDTH * ENERGY_WIDTH],
					  gravnet_biases_t energyBiases[ENERGY_WIDTH],
					  gravnet_weight_t signalWeights[DENSE_8_OUTPUT_WIDTH * SIGNAL_WIDTH],
					  gravnet_biases_t signalBiases[SIGNAL_WIDTH],
					  array<gravnet_exponential_t, static_pow2(LUT_SIZE)>  expLUT) {
	#pragma HLS inline

	hls::stream<int,II*2> multicastNumStream[2];
	multicast<int,2>(numStream,multicastNumStream);

	hls::stream<array<model_input_t, MODEL_INPUT_WIDTH>,II*16> multicast0Stream[2][PAR];
	hls::stream<array<model_input_t, ENERGY_WIDTH>,II*16> energyInputStream[PAR];
	multicast_and_forward<model_input_t,PAR,2,II,MODEL_INPUT_WIDTH,ENERGY_OFFSET,II*16>(inputStream,multicast0Stream,energyInputStream);

	hls::stream<array<dense_relu_t, DENSE_1_OUTPUT_WIDTH>> dense1Stream[PAR];
	for (int p = 0; p < PAR; p++) {
		#pragma HLS unroll
		dense_relu_saturate<model_input_t,
							dense_relu_t,
							dense_weight_t,
							dense_biases_t,
							dense_accum_t,
							MODEL_INPUT_WIDTH,
							DENSE_1_OUTPUT_WIDTH,
							II>(multicast0Stream[0][p], 
								dense1Stream[p],
								dense1Weights,
								dense1Biases);
	}

	hls::stream<array<dense_relu_t,DENSE_1_OUTPUT_WIDTH>,II*16> multicast1Stream[3][PAR];
	multicast<array<dense_relu_t, DENSE_1_OUTPUT_WIDTH>,PAR,3,II>(dense1Stream,multicast1Stream);

	hls::stream<array<gravnet_coordinate_t,DENSE_2_OUTPUT_WIDTH>> dense2Stream[PAR];
	for (int p = 0; p < PAR; p++) {
	#pragma HLS unroll
		dense_saturate<dense_relu_t,
					   gravnet_coordinate_t,
					   gravnet_weight_t,
					   gravnet_biases_t,
					   dense_accum_t,
					   DENSE_1_OUTPUT_WIDTH,
					   DENSE_2_OUTPUT_WIDTH,
					   II>(multicast1Stream[0][p], 
					   	   dense2Stream[p],
					       dense2Weights,
					       dense2Biases);
	}

	hls::stream<array<gravnet_feature_t,DENSE_3_OUTPUT_WIDTH>> dense3Stream[PAR];
	for (int p = 0; p < PAR; p++) {
		#pragma HLS unroll
		dense_saturate<dense_relu_t,
					   gravnet_feature_t,
					   gravnet_weight_t,
					   gravnet_biases_t,
					   dense_accum_t,
					   DENSE_1_OUTPUT_WIDTH,
					   DENSE_3_OUTPUT_WIDTH,
					   II>(multicast1Stream[1][p],
					   	   dense3Stream[p],
					       dense3Weights,
					       dense3Biases);
	}

	hls::stream<array<gravnet_data_t, GRAVNET_1_OUTPUT_WIDTH>> gravnet1Stream[PAR];
	gravnetconv<dense_relu_t,
				gravnet_coordinate_t,
				gravnet_feature_t,
				gravnet_distance_t,
				gravnet_exponential_t,
				gravnet_accum_t,
				gravnet_data_t,
				DENSE_2_OUTPUT_WIDTH,
				DENSE_3_OUTPUT_WIDTH,
				DENSE_1_OUTPUT_WIDTH,
				GRAVNET_1_K,
				N,
				PAR,
				II,
				LUT_SIZE>(dense2Stream,
						  dense3Stream,
						  multicast1Stream[2],
						  gravnet1Stream,
						  expLUT,
						  multicastNumStream[0]);

	hls::stream<array<gravnet_relu_t, DENSE_4_OUTPUT_WIDTH>> dense4Stream[PAR];
	for (int p = 0; p < PAR; p++) {
		#pragma HLS unroll
		dense_relu_saturate<gravnet_data_t,
		gravnet_relu_t,
		gravnet_weight_t,
		gravnet_biases_t,
		gravnet_accum_t,
		GRAVNET_1_OUTPUT_WIDTH,
		DENSE_4_OUTPUT_WIDTH,
		II>(gravnet1Stream[p],
			dense4Stream[p],
		    dense4Weights,
		    dense4Biases);
	}

	hls::stream<array<dense_relu_t, DENSE_5_OUTPUT_WIDTH>> dense5Stream[PAR];
	for (int p = 0; p < PAR; p++) {
		#pragma HLS unroll
		dense_relu_saturate<gravnet_relu_t,
		dense_relu_t,
		dense_weight_t,
		dense_biases_t,
		dense_accum_t,
		DENSE_4_OUTPUT_WIDTH,
		DENSE_5_OUTPUT_WIDTH,
		II>(dense4Stream[p],
			dense5Stream[p],
		    dense5Weights,
		    dense5Biases);
	}

	hls::stream<array<dense_relu_t, DENSE_5_OUTPUT_WIDTH>,II*8> multicast2Stream[2][PAR];
	multicast<array<dense_relu_t, DENSE_5_OUTPUT_WIDTH>, PAR, 2, II>(dense5Stream, multicast2Stream);

	hls::stream<array<dense_relu_t, DENSE_6_OUTPUT_WIDTH>> dense6Stream[PAR];
	for (int p = 0; p < PAR; p++) {
		#pragma HLS unroll
		dense_relu_saturate<dense_relu_t,
		dense_relu_t,
		dense_weight_t,
		dense_biases_t,
		dense_accum_t,
		DENSE_5_OUTPUT_WIDTH,
		DENSE_6_OUTPUT_WIDTH,
		II>(multicast2Stream[0][p],
			dense6Stream[p],
		    dense6Weights,
		    dense6Biases);
	}

	hls::stream<array<dense_relu_t,DENSE_7_OUTPUT_WIDTH>> dense7Stream[PAR];
	for (int p = 0; p < PAR; p++) {
		#pragma HLS unroll
		dense_relu_saturate<dense_relu_t,
							dense_relu_t,
							dense_weight_t,
							dense_biases_t,
							dense_accum_t,
							DENSE_6_OUTPUT_WIDTH,
							DENSE_7_OUTPUT_WIDTH,
							II>(dense6Stream[p],
								dense7Stream[p],
								dense7Weights,
								dense7Biases);
	}

	hls::stream<array<dense_relu_t, DENSE_SCALE_OUTPUT_WIDTH>> denseScaleStream[PAR];
	for (int p = 0; p < PAR; p++) {
		#pragma HLS unroll
		dense_relu_saturate<model_input_t,
							dense_relu_t,
							gravnet_weight_t,
							gravnet_biases_t,
							gravnet_accum_t,
							MODEL_INPUT_WIDTH,
							DENSE_SCALE_OUTPUT_WIDTH,
							II>(multicast0Stream[1][p], 
								denseScaleStream[p],
								denseScaleWeights,
								denseScaleBiases);
	}

	hls::stream<array<dense_relu_t,DENSE_SCALE_OUTPUT_WIDTH+DENSE_5_OUTPUT_WIDTH+DENSE_7_OUTPUT_WIDTH>> concat1Stream[PAR];
	for (int p = 0; p < PAR; p++) {
		#pragma HLS unroll
		concat<dense_relu_t,
			   dense_relu_t,
			   dense_relu_t,
			   dense_relu_t,
			   DENSE_SCALE_OUTPUT_WIDTH,
			   DENSE_5_OUTPUT_WIDTH,
			   DENSE_7_OUTPUT_WIDTH,
			   II>(denseScaleStream[p],
			       multicast2Stream[1][p],
			   	   dense7Stream[p],
			   	   concat1Stream[p]);
	}

	hls::stream<array<dense_relu_t,DENSE_8_OUTPUT_WIDTH>> dense8Stream[PAR];
	for (int p = 0; p < PAR; p++) {
		#pragma HLS unroll
		dense_relu_saturate<dense_relu_t,
			dense_relu_t,
			dense_weight_t,
			dense_biases_t,
			dense_accum_t,
			DENSE_SCALE_OUTPUT_WIDTH+DENSE_5_OUTPUT_WIDTH+DENSE_7_OUTPUT_WIDTH,
			DENSE_8_OUTPUT_WIDTH,
			II>(concat1Stream[p],
				dense8Stream[p],
				dense8Weights,
				dense8Biases);
	}

	hls::stream<array<dense_relu_t,DENSE_8_OUTPUT_WIDTH>> multicast4Stream[5][PAR];
	multicast<array<dense_relu_t,DENSE_8_OUTPUT_WIDTH>,PAR,5,II>(dense8Stream,multicast4Stream);

	hls::stream<array<model_output_t,ENERGY_WIDTH>> energyFactorStream[PAR];
	for (int p = 0; p < PAR; p++) {
		#pragma HLS unroll
		dense_relu_saturate<dense_relu_t,
							model_output_t,
							gravnet_weight_t,
							gravnet_biases_t,
							gravnet_accum_t,
							DENSE_8_OUTPUT_WIDTH,
							ENERGY_WIDTH,
							II>(multicast4Stream[4][p],
								energyFactorStream[p],
								energyWeights,
								energyBiases);
	}

    hls::stream<array<model_output_t,ENERGY_WIDTH>,12> energyStream[PAR];
    multiply<model_input_t,
             model_output_t,
             model_output_t,
             PAR,
             II,
             ENERGY_WIDTH>(energyInputStream,
                           energyFactorStream,
                           energyStream);

	hls::stream<array<model_output_t,TPOS_WIDTH>> tposStream[PAR];
	for (int p = 0; p < PAR; p++) {
		#pragma HLS unroll
		dense_saturate<dense_relu_t,
					   model_output_t,
					   gravnet_weight_t,
					   gravnet_biases_t,
					   gravnet_accum_t,
					   DENSE_8_OUTPUT_WIDTH,
					   TPOS_WIDTH,
					   II>(multicast4Stream[0][p],
					   	   tposStream[p],
					       tposWeights,
					       tposBiases);
	}


	hls::stream<array<model_output_t,TPOS_WIDTH>,8> multicast5Stream[2][PAR];
	multicast<array<model_output_t,TPOS_WIDTH>,PAR,2,II>(tposStream,multicast5Stream);

	hls::stream<array<model_output_t,CCORDS_WIDTH>,12> ccordsStream[PAR];
	for (int p = 0; p < PAR; p++) {
		#pragma HLS unroll
		dense_saturate<dense_relu_t,
					   model_output_t,
					   gravnet_weight_t,
					   gravnet_biases_t,
					   gravnet_accum_t,
					   DENSE_8_OUTPUT_WIDTH,
					   CCORDS_WIDTH,
					   II>(multicast4Stream[1][p],
					   	   ccordsStream[p],
					       ccordsWeights,
					       ccordsBiases);
	}

	hls::stream<array<model_output_t,BETA_WIDTH>> betaStream[PAR];
	for (int p = 0; p < PAR; p++) {
		#pragma HLS unroll
		dense_saturate<dense_relu_t,
					   model_output_t,
					   gravnet_weight_t,
					   gravnet_biases_t,
					   gravnet_accum_t,
					   DENSE_8_OUTPUT_WIDTH,
					   BETA_WIDTH,
					   II>(multicast4Stream[2][p],
					   	   betaStream[p],
					       betaWeights,
					       betaBiases);
	}

	hls::stream<array<model_output_t,BETA_WIDTH>,8> multicast6Stream[2][PAR];
	multicast<array<model_output_t,BETA_WIDTH>,PAR,2,II>(betaStream,multicast6Stream);

	hls::stream<array<model_output_t,SIGNAL_WIDTH>,II> signalStream[PAR];
	for (int p = 0; p < PAR; p++) {
		#pragma HLS unroll
		dense_saturate<dense_relu_t,
					   model_output_t,
					   gravnet_weight_t,
					   gravnet_biases_t,
					   gravnet_accum_t,
					   DENSE_8_OUTPUT_WIDTH,
					   SIGNAL_WIDTH,
					   II>(multicast4Stream[3][p],
					   	   signalStream[p],
					       signalWeights,
					       signalBiases);
	}

	hls::stream<ap_uint<N>> condensationPoints;
	condensation_point_selection<model_output_t,
								 cps_distance_t,
								 cps_beta_t,
								 cps_identifier_t,
								 BETA_WIDTH,
								 TPOS_WIDTH,
								 N,
								 PAR,
								 II>(multicast5Stream[1],
								     multicast6Stream[1],
								     condensationPoints,
								     betaThreshold,
								     isolationThreshold);
 
	hls::stream<array<model_output_t,MODEL_OUTPUT_WIDTH>, II*16> concatStream[PAR];
	for (int p = 0; p < PAR; p++) {
		#pragma HLS unroll
		concat<model_output_t,
			   BETA_WIDTH,
			   ENERGY_WIDTH,
			   TPOS_WIDTH,
			   SIGNAL_WIDTH,
			   CCORDS_WIDTH,
			   II>(multicast6Stream[0][p],
			       energyStream[p],
			       multicast5Stream[0][p],
			       signalStream[p],
			       ccordsStream[p],
			       concatStream[p]);
	}

	mask_cps<model_output_t,
		     N,
		     PAR,
		     II,
		     MODEL_OUTPUT_WIDTH,
		     BETA_OFFSET>(concatStream,
			  			  multicastNumStream[1],
			  			  condensationPoints,
			  			  outputStream,
			  			  lastStream);
}

#endif