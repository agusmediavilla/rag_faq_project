from build_index import build_index
from query import run_query


if __name__ == "__main__":
    build_index()
    run_query("How can an employee reset a forgotten password?", with_eval=True)
