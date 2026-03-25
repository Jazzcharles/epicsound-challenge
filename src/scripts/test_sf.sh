CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,7 python tools/run_net.py \
--cfg configs/EPIC-Sounds/slowfast/SLOWFASTAUDIO_8x8_R50.yaml \
TRAIN.ENABLE False \
TEST.ENABLE True \
NUM_GPUS 7 \
OUTPUT_DIR output_dir \
EPICSOUNDS.AUDIO_DATA_FILE /raid/jilanxu/data/EPIC_audio.hdf5 \
EPICSOUNDS.ANNOTATIONS_DIR /home/jilanxu/epic-sounds-annotations/ \
TEST.CHECKPOINT_FILE_PATH /remote-home/jilanxu/checkpoints/slowfast/SLOWFAST_EPIC_SOUNDS.pyth \
EPICSOUNDS.TEST_LIST EPIC_Sounds_recognition_test_timestamps.pkl