import pandas as pd
import os
from sklearn.model_selection import train_test_split
import logging
import yaml

# =========================
# Logging Configuration
# =========================

log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)

logger = logging.getLogger("data_ingestion")
logger.setLevel(logging.DEBUG)

# Console Handler
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)

# File Handler
log_file_path = os.path.join(log_dir, "data_ingestion.log")

file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel(logging.DEBUG)

# Formatter
formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

# Add Handlers
logger.addHandler(console_handler)
logger.addHandler(file_handler)

def load_params(params_path: str) -> dict:
    """Load parameters from a YAML file."""
    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)
        logger.debug('Parameters retrieved from %s', params_path)
        return params
    except FileNotFoundError:
        logger.error('File not found: %s', params_path)
        raise
    except yaml.YAMLError as e:
        logger.error('YAML error: %s', e)
        raise
    except Exception as e:
        logger.error('Unexpected error: %s', e)
        raise

# =========================
# Load Data
# =========================

def load_data(data_url: str) -> pd.DataFrame:
    """Load data from CSV file."""

    try:
        df = pd.read_csv(data_url)

        logger.info("Data loaded successfully from %s", data_url)

        return df

    except pd.errors.ParserError as e:
        logger.error(
            "Parser error while loading data from %s : %s",
            data_url,
            str(e)
        )
        raise

    except Exception as e:
        logger.error(
            "Unexpected error while loading data from %s : %s",
            data_url,
            str(e)
        )
        raise


# =========================
# Preprocess Data
# =========================

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess the dataset."""

    try:
        # Drop unnecessary columns
        df.drop(
            columns=['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'],
            inplace=True
        )

        # Rename columns
        df.rename(
            columns={
                'v1': 'target',
                'v2': 'text'
            },
            inplace=True
        )

        logger.debug("Data preprocessing completed")

        return df

    except KeyError as e:
        logger.error("Missing column in dataframe: %s", str(e))
        raise

    except Exception as e:
        logger.error(
            "Unexpected error during preprocessing: %s",
            str(e)
        )
        raise


# =========================
# Save Data
# =========================

def save_data(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    data_path: str
) -> None:
    """Save train and test data."""

    try:
        raw_data_path = os.path.join(data_path, "raw")

        os.makedirs(raw_data_path, exist_ok=True)

        train_data.to_csv(
            os.path.join(raw_data_path, "train.csv"),
            index=False
        )

        test_data.to_csv(
            os.path.join(raw_data_path, "test.csv"),
            index=False
        )

        logger.info(
            "Train and test data saved successfully at %s",
            raw_data_path
        )

    except Exception as e:
        logger.error(
            "Error occurred while saving data: %s",
            str(e)
        )
        raise


# =========================
# Main Function
# =========================

def main():

    try:
        params = load_params(params_path='params.yaml')
        test_size = params['data_ingestion']['test_size']
        #test_size = 0.21
        data_path = (
            "https://raw.githubusercontent.com/"
            "vikashishere/Datasets/main/spam.csv"
        )

        # Load data
        df = load_data(data_url=data_path)

        # Preprocess data
        final_df = preprocess_data(df)

        # Train test split
        train_data, test_data = train_test_split(
            final_df,
            test_size=test_size,
            random_state=2
        )

        logger.info("Train-test split completed")

        # Save data
        save_data(
            train_data=train_data,
            test_data=test_data,
            data_path="./data"
        )

        logger.info("Data ingestion pipeline completed successfully")

    except Exception as e:
        logger.error(
            "An error occurred in main function: %s",
            str(e)
        )
        raise


# =========================
# Driver Code
# =========================

if __name__ == "__main__":
    main()