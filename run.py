import os
from inference import load_models, predict
import kaggle_evaluation.rsna_inference_server
import polars as pl
from visualization import display_submission

def main():
    load_models()
    inference_server = kaggle_evaluation.rsna_inference_server.RSNAInferenceServer(predict)
    if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
        inference_server.serve()
    else:
        inference_server.run_local_gateway()
        submission_df = pl.read_parquet('/kaggle/working/submission.parquet')
        display_submission(submission_df)

if __name__ == '__main__':
    main() 