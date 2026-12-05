import src.lmg_imp as lmg
from src.utils import (
    export_data,
    get_test_df_path,
    get_df_path,
)
from src.residual_func import get_X_y
import argparse
import json
from pathlib import Path
import pandas as pd


def get_quantiles(n_boots, impact_type, setup, export_dir):
    boot_list = []
    for boot_iter in range(n_boots):
        if boot_iter % 500 == 0:
            print(f"\t\t{boot_iter} / {n_boots}")
        boot_series = pd.read_csv(
            export_dir / "tables/LMG" / impact_type / setup / f"{boot_iter}.tsv",
            index_col=0,
            sep="\t",
        )
        boot_series.rename(columns={"avg_increase": f"avg_increase_{boot_iter}"})
        boot_list.append(boot_series["avg_increase"])
    boot_vals_df = pd.concat(boot_list, axis=1)
    ci = boot_vals_df.quantile([0.025, 0.975], axis=1).T
    ci.columns = ["ci_lower", "ci_upper"]
    return ci


def get_X_y_train_test(
    train_data_dir,
    test_data_dir,
    llm_model,
    agg_type,
    desc_seg_type,
    impact_type,
    temp,
    boot_idx_list,
):
    """
    Load train/test sets for X and y. Create bootstrapped test sets if boot_idx_list is passed


    """
    # Construct config_dict for get_X_y() param
    config_dict = {
        "agg_type": agg_type,
        "desc_seg_type": desc_seg_type,
        "impact_type": impact_type,
    }

    train_df_path = get_df_path(
        df_dir=train_data_dir,
        llm_model=llm_model,
        agg_type=agg_type,
        desc_seg_type=desc_seg_type,
        impact_type=impact_type,
        temp=temp,
    )
    train_df = pd.read_parquet(train_df_path)
    X_train, y_train = get_X_y(df=train_df, config_dict=config_dict, scale=False)
    test_df_path = get_test_df_path(
        df_dir=test_data_dir,
        llm_model=llm_model,
        agg_type=agg_type,
        desc_seg_type=desc_seg_type,
        impact_type=impact_type,
        temp=temp,
    )
    test_df = pd.read_parquet(test_df_path)
    X_test, y_test = get_X_y(df=test_df, config_dict=config_dict, scale=False)

    if boot_idx_list is None:
        return X_train, y_train, X_test, y_test
    return X_train, y_train, X_test.iloc[boot_idx_list], y_test.iloc[boot_idx_list]


def get_imp(
    all_perm_dir,
    train_data_dir,
    test_data_dir,
    export_dir,
    model_config_dict,
    setup,
    llm_model,
    temp,
    start_perm,
    end_perm,
    boot_iter="baseline",
    boot_idx_list=None,
    n_jobs=1,
):
    if boot_iter != "baseline" and boot_idx_list == None:
        raise ValueError(
            f"`boot_idx_list` must be non-null when `boot_iter` != 'baseline' --> Got `boot_iter` = {boot_iter}"
        )
    if boot_iter == "baseline" and boot_idx_list != None:
        raise ValueError(
            f"`boot_idx_list` must be null when `boot_iter` == 'baseline' --> Got `boot_idx_list` = {boot_idx_list}"
        )
    # This func will do bootstrap shuffling if boot_idx_list is passed
    X_train, y_train, X_test, y_test = get_X_y_train_test(
        train_data_dir=train_data_dir,
        test_data_dir=test_data_dir,
        llm_model=llm_model,
        agg_type=model_config_dict["agg_type"],
        desc_seg_type=model_config_dict["desc_seg_type"],
        impact_type=model_config_dict["impact_type"],
        temp=temp,
        boot_idx_list=boot_idx_list,
    )
    perm_df = lmg.get_confirm_lmg(
        parent_perm_dir=all_perm_dir,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        model_config_dict=model_config_dict,
        start_perm=start_perm,
        end_perm=end_perm,
        n_jobs=n_jobs,
    )
    export_data(
        data_to_export=perm_df,
        export_path=export_dir
        / f"tables/LMG"
        / model_config_dict["impact_type"]
        / setup
        / f"{boot_iter}.tsv",
        remove_existing=False,
    )


def build_parser():
    parser = argparse.ArgumentParser(
        prog="confirmatory_lmg_importance",
        description="LMG importance w/ bootstrapping integration for downstream 95% CIs",
    )
    parser.add_argument("--all_perm_dir", type=Path)
    parser.add_argument("--train_data_dir", type=Path)
    parser.add_argument("--test_data_dir", type=Path)
    parser.add_argument("--export_dir", type=Path)
    parser.add_argument("--model_config_dict", type=json.loads)
    parser.add_argument("--setup", type=str)
    parser.add_argument("--llm_model", type=str)
    parser.add_argument("--temp", type=str)
    parser.add_argument("--start_perm", type=int)
    parser.add_argument("--end_perm", type=int)
    parser.add_argument("--boot_iter", type=str)
    parser.add_argument("--boot_idx_list", type=json.loads)
    parser.add_argument("--n_jobs", type=int)

    return parser


def main(argv=None):
    ## Parse args
    args = build_parser().parse_args(argv)
    boot_iter = int(args.boot_iter) if args.boot_iter != "baseline" else args.boot_iter
    get_imp(
        all_perm_dir=args.all_perm_dir,
        train_data_dir=args.train_data_dir,
        test_data_dir=args.test_data_dir,
        export_dir=args.export_dir,
        model_config_dict=args.model_config_dict,
        setup=args.setup,
        llm_model=args.llm_model,
        temp=args.temp,
        start_perm=args.start_perm,
        end_perm=args.end_perm,
        boot_iter=boot_iter,
        boot_idx_list=args.boot_idx_list,
        n_jobs=args.n_jobs,
    )


if __name__ == "__main__":
    main()
