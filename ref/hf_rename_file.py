from huggingface_hub import HfApi, CommitOperationCopy, CommitOperationDelete

api = HfApi()
api.create_commit(
    repo_id="your-username/your-repo",
    operations=[
        CommitOperationCopy(src_path_in_repo="old_name.txt", path_in_repo="new_name.txt"),
        CommitOperationDelete(path_in_repo="old_name.txt"),
    ],
    commit_message="Rename file"
)
