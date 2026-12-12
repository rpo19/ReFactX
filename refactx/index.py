import pickle
from psycopg import sql
from copy import deepcopy
import requests
import warnings
from requests.adapters import HTTPAdapter, Retry
import os
import gzip
import time
from tqdm import trange
from urllib.parse import urlparse, parse_qs
from transformers import ProcessorMixin


from refactx.SimpleCache import SimpleCache

DEFAULT_CONFIGKEY=-200
DEFAULT_ROOTKEY=-100
DEFAULT_SWITCH_PARAMETER=7

def _load_cache(cache):
    if cache == 'simple':
        cache = SimpleCache()
    elif isinstance(cache, str):
        raise ValueError(f'Unknown cache type: {cache}')
    return cache

def load_index(url, **kwargs):
    if isinstance(url, list):
        return _load_index_from_triple_list(url, **kwargs)
    elif os.path.isfile(url):
        if url.endswith((".pkl", ".pickle")):
            return _load_local_index(url)
        return _load_index_from_txt(url, **kwargs)
    elif url.startswith('postgresql://') or url.startswith('postgres://'):
        return _load_index_from_postgresql(url, **kwargs)
    elif url.startswith('http://') or url.startswith('https://'):
        return _load_http_index(url, **kwargs)
    else:
        raise ValueError(f'Unknown URL type: {url}')

def _load_http_index(url, configkey=DEFAULT_CONFIGKEY, cache='simple', rootcert=None):
    cache = _load_cache(cache)
    # tablename in url
    if rootcert is None:
        rootcert = os.environ.get('HTTP_ROOTCERT')
    if rootcert and rootcert.lower() == 'false':
        rootcert = False
    if rootcert == False:
        import urllib3
        urllib3.disable_warnings()
    index = HTTPPostgresTrieIndex(
        base_url = url,
        cache = cache,
        configkey=configkey,
        rootcert = rootcert
    )

    return index

def _load_index_from_string(triple_text, tokenizer=None, add_special_tokens=False, clean=True, batch_size=100):
    assert tokenizer is not None, 'tokenizer must be provided when loading from text.'
    index = DictIndex()
    index.set_tokenizer(tokenizer)
    index.verbalized_triples = triple_text.split('\n')
    index.tokenize_triples(add_special_tokens, batch_size)
    if clean:
        index.clean()

    return index

def _load_index_from_triple_list(triple_lst, tokenizer=None, add_special_tokens=False, clean=True, batch_size=100):
    assert tokenizer is not None, 'tokenizer must be provided when loading from triple list.'
    index = DictIndex()
    index.set_tokenizer(tokenizer)
    index.verbalized_triples = triple_lst
    index.tokenize_triples(add_special_tokens, batch_size)
    if clean:
        index.clean()

    return index

def _load_index_from_txt(path, tokenizer=None, add_special_tokens=False, clean=True, batch_size=100):
    assert tokenizer is not None, 'tokenizer must be provided when loading from text file.'
    index = DictIndex()
    index.set_tokenizer(tokenizer)
    index.load_from_path(path)
    index.tokenize_triples(add_special_tokens, batch_size)
    if clean:
        index.clean()

    return index

def _parse_postgresql_url(url):
    # postgres://user:pwd@host:port/dbname?table_name=tablename&switch_parameter=7&rootkey=500000
    # Parse the URL
    parsed = urlparse(url)

    # Remove the query part
    url_without_query = url.split("?", 1)[0]

    # Parse the query into a dict (values are lists by default)
    parsed_query = parse_qs(parsed.query)
    parsed_query_flattened = {}

    for key, value in parsed_query.items():
        parsed_query_flattened[key] = value[0] if isinstance(value, list) and len(value) == 1 else value

    return url_without_query, parsed_query_flattened

def _load_index_from_postgresql(url, configkey=DEFAULT_CONFIGKEY, cache='simple', tablename=None, **kwargs):
    # postgres://user:pwd@host:port/dbname?table_name=tablename&switch_parameter=7&rootkey=500000
    # Parse the URL
    url_without_query, parsed_query = _parse_postgresql_url(url)

    table_name = parsed_query.get('tablename', tablename)
    if table_name is None:
        raise ValueError("PostgreSQL index requires a 'tablename' URL parameter or argument")

    import psycopg
    postgresql_connection = psycopg.connect(url_without_query)

    cache = _load_cache(cache)

    index = PostgresTrieIndex(
        postgresql_connection=postgresql_connection,
        table_name=table_name,
        cache=cache,
        configkey=configkey,
        postgres_url=url_without_query,
    )

    return index

def populate_postgres_index(file_reader, postgres_url, tokenizer, table_name, batch_size=5000, rootkey = DEFAULT_ROOTKEY, configkey=DEFAULT_CONFIGKEY, switch_parameter = DEFAULT_SWITCH_PARAMETER, total_number_of_triples=None, prefix='', tokenizer_batch_size=5000, add_special_tokens=False, count_leaves=True, debug=False):
    if not tokenizer.is_fast:
        print('WARNING: tokenizer is not fast.')

    index = PostgresIngestIndex(
                rootkey=rootkey,
                configkey=configkey,
                switch_parameter=switch_parameter,
                table_name=table_name,
                tokenizer_name=tokenizer.name_or_path,
                )

    def batch_append(nested_token_ids, index):
        for sequence in nested_token_ids:
            index.add(sequence)

    tbar_update = batch_size
    count = 0

    import psycopg
    from tqdm import tqdm
    with psycopg.connect(postgres_url, autocommit=False) as conn:
        with conn.cursor() as cur:
            # Create table and ensure index
            # and pkey are not present for fast ingestion
            cur.execute(index.create_table_query)
            cur.execute(index.drop_pkey_query)
            cur.execute(index.drop_index_query)
            conn.commit()

            cur.execute(index.check_indexes_query)
            count_indexes = cur.fetchone()[0]
            assert count_indexes == 0, f"Expected 0 indexes, but found {count_indexes}"

            cur.execute(index.truncate_query)
            with cur.copy(index.copy_query) as copy:
                with tqdm(total=total_number_of_triples) as pbar:
                    tokenizer_batch = []
                    for count, bline in enumerate(file_reader):
                        try:
                            line = bline.decode()
                            if line[-1] == '\n':
                                line = line[:-1]

                            line = prefix + line

                            tokenizer_batch.append(line)

                            if len(tokenizer_batch) == tokenizer_batch_size:
                                ids = tokenizer(tokenizer_batch, add_special_tokens=add_special_tokens)['input_ids']
                                tokenizer_batch = []

                                batch_append(ids, index)

                            if count % batch_size == 0 and count > 0:
                                # batch on number or rows processed
                                for row in index.get_rows():
                                    copy.write_row(row)

                                if count_leaves:
                                    try:
                                        lfc = index.count_leaves(fail_on_wrong_num=True)
                                    except WrongNumleavesException as e:
                                        print(e, 'at', count)

                                # reset batch
                                index.reset()

                                if debug:
                                    print('DEBUG! Breaking after first batch.')
                                    break

                            if count % tbar_update == 0:
                                pbar.n = count
                                pbar.refresh()

                        except EOFError:
                            print('Reached end of file.')
                            break  # End of file reached
                        except Exception as e:
                            print(f'Encountered exception at {count}')
                            raise e

                config_row = index.get_config_row()
                copy.write_row(config_row)

            conn.commit()

            print('Ingestion finished.')
            print('Creating index.')
            cur.execute(index.create_index_query)
            print('Creating primary key.')
            cur.execute(index.create_pkey_query)
            conn.commit()

class EmptyIndexException(Exception):
    pass

class TripleNotFoundException(Exception):
    pass

class WrongNumleavesException(Exception):
    pass

class Index():
    # Whether concurrent ``next_tokens`` calls are safe.  In-memory tries are
    # read-only during decoding; PostgreSQL/HTTP backends share a connection or
    # client and must stay sequential.
    is_thread_safe = False

    def __init__(self) -> None:
        self.tokenizer = None

    def set_tokenizer(self, tokenizer):
        self.tokenizer = tokenizer

    def add(self, sequence):
        pass

    def next_tokens(self, sequence: list, **kwargs) -> dict:
        token = 0
        numleaves = 10
        extra = {}
        return {token: numleaves,}, extra

    def subtract_tokens(self, tokens_a: list, tokens_b: list) -> None:
        for token in list(tokens_a.keys()):
            if token in tokens_b:
                diff = tokens_a[token] - tokens_b[token] # TODO transform subtract tokens in a prob modifier
                if diff <= 0:
                    # branch completely visited
                    # forbid generating again same triple
                    del tokens_a[token]
                else:
                    tokens_a[token] = diff

    def load_from_path(self, path):
        fopen = open, 'r'
        if path.endswith('.gz'):
            fopen = gzip.open, 'rt'
        with fopen[0](path, fopen[1]) as fd:
            self.verbalized_triples = fd.readlines()
        self.verbalized_triples = list(map(lambda x: x.replace('\n',''), self.verbalized_triples))

    def batch_append(self, nested_token_ids):
        for sequence in nested_token_ids:
            self.add(sequence)

    def tokenize_triples(self, add_special_tokens=False, batch_size=100, split_suffix=None):
        """Tokenize ``verbalized_triples`` into the trie.  With ``split_suffix`` a
        line ending with it is tokenized without it and the suffix tokens are
        appended, so the terminator is always its own token (e.g. the closing
        backtick of the tick format, which Qwen otherwise merges into ``)`` + backtick)."""
        tok = self.tokenizer.tokenizer if isinstance(self.tokenizer, ProcessorMixin) else self.tokenizer
        suffix_ids = (tok.encode(split_suffix, add_special_tokens=False) if split_suffix else None)
        for batch_start in trange(0, len(self.verbalized_triples), batch_size):
            batch_end = batch_start + batch_size
            if batch_end >= len(self.verbalized_triples):
                batch_end = len(self.verbalized_triples)

            batch = self.verbalized_triples[batch_start:batch_end]
            if self.tokenizer is None:
                raise ValueError('tokenizer must be set before tokenizing triples.')
            if suffix_ids:
                ends = [line.endswith(split_suffix) for line in batch]
                batch = [line[:-len(split_suffix)] if e else line for line, e in zip(batch, ends)]
            ids = tok(text=batch, add_special_tokens=add_special_tokens)['input_ids']
            if suffix_ids:
                ids = [i + suffix_ids if e else i for i, e in zip(ids, ends)]

            self.batch_append(ids)

    def clean(self):
        del self.verbalized_triples


class RoutedIndex(Index):
    """Dispatch ``next_tokens`` to one of several indexes per decode state.

    A constrained decode state may come from any dataset in a mixed training
    batch.  The caller stores the KB table name on the state (by default in
    ``state.index_table``); every lookup is then routed to the matching index.
    This keeps a single constrained processor usable across Wikidata and
    Freebase batches instead of requiring one generation call per index.

    The indexes must share the tokenizer and the PostgreSQL trie settings
    (``switch_parameter``, ``rootkey``), which is the case for the ``qwen36``
    and ``qwen36fb*`` tables populated with the same tokenizer.
    """

    def __init__(self, indexes: dict, default: str | None = None,
                 key_attr: str = "index_table"):
        super().__init__()
        if not indexes:
            raise ValueError("RoutedIndex requires at least one index")
        self.indexes = dict(indexes)
        self.default = default or next(iter(self.indexes))
        if self.default not in self.indexes:
            raise ValueError(
                f"RoutedIndex default {self.default!r} is not one of "
                f"{sorted(self.indexes)}"
            )
        self.key_attr = key_attr
        self.is_thread_safe = all(
            getattr(index, "is_thread_safe", False)
            for index in self.indexes.values()
        )

        switch_parameters = {
            getattr(index, "switch_parameter", None)
            for index in self.indexes.values()
        }
        switch_parameters.discard(None)
        if len(switch_parameters) > 1:
            raise ValueError(
                "RoutedIndex requires the same switch_parameter for all "
                f"indexes, got {sorted(switch_parameters)}"
            )
        self.switch_parameter = next(iter(switch_parameters), None)

        rootkeys = {getattr(index, "rootkey", None) for index in self.indexes.values()}
        rootkeys.discard(None)
        if len(rootkeys) > 1:
            raise ValueError(
                f"RoutedIndex requires the same rootkey for all indexes, got {sorted(rootkeys)}"
            )
        self.rootkey = next(iter(rootkeys), None)
        self.tokenizer_name = getattr(self.default_index, "tokenizer_name", None)
        self._missing_warned = set()

    @property
    def default_index(self):
        return self.indexes[self.default]

    def set_tokenizer(self, tokenizer):
        super().set_tokenizer(tokenizer)
        for index in self.indexes.values():
            index.set_tokenizer(tokenizer)

    def resolve(self, state=None):
        """Return the index selected by ``state``, falling back to the default."""
        name = getattr(state, self.key_attr, None) if state is not None else None
        index = self.indexes.get(name)
        if index is not None:
            return index
        if name is not None and name not in self._missing_warned:
            self._missing_warned.add(name)
            warnings.warn(
                f"RoutedIndex has no index for {name!r}; using {self.default!r}. "
                f"Available: {sorted(self.indexes)}",
                RuntimeWarning,
                stacklevel=2,
            )
        return self.default_index

    def next_tokens(self, sequence, **kwargs):
        return self.resolve(kwargs.get("state")).next_tokens(sequence, **kwargs)

    def flush_cache(self):
        for index in self.indexes.values():
            flush = getattr(index, "flush_cache", None)
            if callable(flush):
                flush()


class DictIndex(Index):
    is_thread_safe = True

    def __init__(self, tree = None):
        super().__init__()
        self.tree = None
        self.reset(tree)

    def reset(self, tree = None):
        if tree is None:
            self.tree = [0, []]
        else:
            self.tree = tree

    def __eq__(self, other):
        if self is other:
            return True
        elif type(self) != type(other):
            return False
        else:
            return self.tree == other.tree

    def __ne__(self, other):
        return not self == other

    def __len__(self):
        length = 0
        if self.tree:
            length = self.tree[0]
        return length

    def _str_tree_dict(self, tree_dict, level=0, spacer='\t'):
        if len(tree_dict) == 0:
            _str = '{}'
        else:
            _str = '{\n'
            _str += ',\n'.join('{}{}: {}'.format(spacer * level, key, self._str_tree(value, level+1)) for key, value in tree_dict.items())
            _str += '}'
        return _str

    def _str_tree(self, tree, level=0, spacer='\t'):
        if not tree:
            return None.__str__()
        cursor = 0
        _str_dict = ''
        while cursor < len(tree[1]):
            if isinstance(tree[1][cursor], dict):
                if cursor > 0:
                    _str_dict += ', '
                _str_dict += self._str_tree_dict(tree[1][cursor], level+1)
                break
            cursor += 1
        _str = '{}[{}, [{}{}]]'.format(spacer * level, tree[0], ', '.join(map(str, tree[1][:cursor])), _str_dict)
        return _str

    def __str__(self):
        return self._str_tree(self.tree)

    def __repr__(self):
        return '{}\n{}'.format(super().__repr__(), self.__str__())

    def __short_repr__(self):
        return super().__repr__()

    def __json__(self, copy=True):
        return {
            'tree': deepcopy(self.tree) if copy else self.tree,
        }

    @staticmethod
    def _copy_tree(tree):
        """Fast structural clone of a trie (much cheaper than deepcopy)."""
        if isinstance(tree, list):
            return [DictIndex._copy_tree(item) for item in tree]
        if isinstance(tree, dict):
            return {key: DictIndex._copy_tree(value) for key, value in tree.items()}
        return tree

    def copy(self):
        return DictIndex(tree=self._copy_tree(self.tree))

    def add(self, sequence, new_leaf=False):
        # could be replaced with to_dict and merge
        # but could be useful to avoid recursion
        # supports duplicates

        level = self.tree
        cursor = 0
        level_cursor = 0 # necessary to avoid recursion
        prev_levels = [] # need to keep track to increase numleaves
        while cursor < len(sequence):
            if level_cursor == len(level[1]):
                # level[0] = 1 # increment in the end
                level[1][level_cursor:] = sequence[cursor:]
                if level[0] == 0:
                    new_leaf = True
                break # nothing more to do
            # elif isinstance(level[1], list):
            else:
                if isinstance(level[1][level_cursor], dict):
                    # found a branch
                    if sequence[cursor] in level[1][level_cursor]:
                        # go on with this branch
                        prev_levels.append(level)
                        level = level[1][level_cursor][sequence[cursor]]
                        level_cursor = 0
                    else: # new branch
                        # found another leaf
                        # save prev levels for final increment
                        prev_levels.append(level)
                        new_leaf = True

                        new_branch = [0, []]
                        level[1][level_cursor][sequence[cursor]] = new_branch
                        level = new_branch # continue with new branch: end in == 0
                        level_cursor = 0
                else: # is int
                    if sequence[cursor] != level[1][level_cursor]:
                        # divide in 2 branches
                        new_branch = [0, []]
                        level[1][level_cursor] = {
                            level[1][level_cursor]: [level[0], level[1][level_cursor + 1:]], # previous branch
                            sequence[cursor]: new_branch
                        }

                        # found another leaf
                        # save prev levels for final increment
                        prev_levels.append(level)
                        new_leaf = True

                        del level[1][level_cursor + 1:]
                        level = new_branch # continue with new branch: ends in == 0
                        level_cursor = 0
                    else:
                        level_cursor += 1
            cursor += 1

        if new_leaf:
            level[0] += 1
            for level in prev_levels:
                level[0] += 1

    def next_tokens(self, sequence, **kwargs):
        level = self.tree
        cursor = 0
        level_cursor = 0

        if level[0] == 0:
            raise EmptyIndexException()

        # visit the tree following sequence
        while cursor < len(sequence) and level_cursor < len(level[1]):
            if isinstance(level[1][level_cursor], dict):
                # found a branch
                if sequence[cursor] in level[1][level_cursor]:
                    # go on with this branch
                    level = level[1][level_cursor][sequence[cursor]]
                    level_cursor = 0
                else: # new branch
                    raise TripleNotFoundException(sequence)
            else: # is int
                if sequence[cursor] != level[1][level_cursor]:
                    msg = str(sequence)
                    if self.tokenizer:
                        sequence_positive = [id for id in sequence if id >= 0]
                        msg += self.tokenizer.decode(sequence_positive)
                    raise TripleNotFoundException(msg)
                else:
                    level_cursor += 1
            cursor += 1

        # get next_tokens
        if level_cursor >= len(level[1]):
            # end of triple
            _next_tokens = {}
        elif isinstance(level[1][level_cursor], dict):
            # multiple children
            _next_tokens = {k:v[0] for k,v in level[1][level_cursor].items()}
        else: # is int
            _next_tokens = {level[1][level_cursor]: level[0]}

        return _next_tokens, {}

    def to_dict(self, sequence, numleaves, subtree=[]):
        if subtree:
            sequence = [*sequence, *subtree]
        return [numleaves, sequence]

    def count_leaves(self, tree=None, update_numleaves=False, fail_on_wrong_num=False):
        if tree is None:
            tree = self.tree
        numleaves = 0
        for cursor in range(len(tree[1])):
            if isinstance(tree[1][cursor], dict):
                for childtree in tree[1][cursor].values():
                    numleaves += self.count_leaves(childtree)
                break
        if numleaves == 0 and (len(tree[1]) > 0 or tree[0] > 0):
            # no dict found: a leaf. Its sequence can be empty when two facts
            # diverge at their last token (arrow format: "X ." vs "X og Y .").
            numleaves = 1
        if numleaves != tree[0]:
            msg = f'WrongNumleaves: tree {tree[0]} != count {numleaves}'
            if fail_on_wrong_num:
                raise WrongNumleavesException(msg)
            else:
                print(msg)
        if update_numleaves:
            tree[0] = numleaves
        return numleaves

    def merge_dict(self, src, dst, dst_numleaves=None, update_numleaves=True):
        if dst_numleaves is None:
            dst_numleaves = sum(map(lambda x: x[0], dst.values()))
        for key in src:
            if key in dst:
                # sum numleaves
                old_numleaves = dst[key][0]
                new_numleaves = self.merge(src[key], dst[key], update_numleaves)

                if update_numleaves:
                    dst_numleaves = dst_numleaves - old_numleaves + new_numleaves
                    # assert dst_numleaves >= 0
            else:
                # If the key exists only in `src`, the value from the `src` object will be used.
                # found new branch to add
                dst[key] = src[key]
                if update_numleaves:
                    dst_numleaves += src[key][0]

        return dst_numleaves


    def merge(self, src, dst=None, update_numleaves=True):
        '''
        Assumption: no duplicates
        TODO: check for duplicates
        Does not support substrings (triples always end with .)
        '''
        if dst is None:
            dst = self.tree
        if len(src) > 0:
            cursor = 0
            while cursor < len(src[1]):
                if cursor == len(dst[1]):
                    # dst and src are single branch sequences so far
                    dst[1][cursor:] = src[1][cursor:]
                    # src includes dst
                    if update_numleaves or dst[0] == 0: # or initialize
                        dst[0] = src[0]
                    # no more to do
                    return dst[0]

                elif isinstance(dst[1][cursor], dict) or isinstance(src[1][cursor], dict):
                    # found branch division
                    if not isinstance(src[1][cursor], dict):
                        src[1][cursor] = {
                            src[1][cursor]: [src[0], src[1][cursor + 1:]], # src branch
                        }
                    if not isinstance(dst[1][cursor], dict):
                        dst[1][cursor] = {
                            dst[1][cursor]: [dst[0], dst[1][cursor + 1:]], # dst branch
                        }
                        del dst[1][cursor + 1:]
                    # now both are dict
                    new_numleaves = self.merge_dict(src[1][cursor], dst[1][cursor], dst_numleaves=dst[0], update_numleaves=update_numleaves)
                    if update_numleaves:
                        dst[0] = new_numleaves
                    return dst[0]
                else:
                    # int int
                    if dst[1][cursor] != src[1][cursor]:
                        # divide in 2 branches
                        dst[1][cursor] = {
                            dst[1][cursor]: [dst[0], dst[1][cursor + 1:]], # dst branch
                            src[1][cursor]: [src[0], src[1][cursor + 1:]] # src branch
                        }
                        del dst[1][cursor + 1:]
                        # src and dst are different branches
                        if update_numleaves:
                            dst[0] += src[0]
                        return dst[0]
                    # else:
                    #     pass # go on with the loop

                cursor += 1
        return dst[0]

class LocalIndex(DictIndex):
    """In-memory trie loaded from a pickle instead of PostgreSQL."""

    def __init__(self, tree=None, rootkey: int = -100,
                 switch_parameter: int = 7, tokenizer_name: str | None = None):
        super().__init__(tree)
        self.rootkey = rootkey
        self.switch_parameter = switch_parameter
        self.tokenizer_name = tokenizer_name
        self.cache = None


def save_local_index(index: DictIndex, path: str, rootkey: int = -100,
                     switch_parameter: int = 7,
                     tokenizer_name: str | None = None) -> None:
    payload = {
        "tree": index.tree,
        "rootkey": rootkey,
        "switch_parameter": switch_parameter,
        "tokenizer_name": tokenizer_name,
    }
    with open(path, "wb") as fd:
        pickle.dump(payload, fd, protocol=pickle.HIGHEST_PROTOCOL)


def _load_local_index(path: str) -> LocalIndex:
    with open(path, "rb") as fd:
        payload = pickle.load(fd)
    return LocalIndex(
        tree=payload["tree"],
        rootkey=payload.get("rootkey", -100),
        switch_parameter=payload.get("switch_parameter", 7),
        tokenizer_name=payload.get("tokenizer_name"),
    )


class Cache():
    def __init__(self, cache_db):
        self.cache_db = cache_db

    # key --> (children, childrenleaves, subtree)
    def add(self, sequence):
        pass

    def next_tokens(self, sequence, **kwargs):
        next_tokens, subtree_cache = None, None
        return next_tokens, subtree_cache

class PostgresTrieIndex(Index):
    def __deepcopy__(self, memo):
        # Read-only handle to a shared DB connection: copies must reuse it.
        # Deep-copying it produced an uninitialised object (no rootkey, no connection).
        return self

    def __init__(self, postgresql_connection, table_name, switch_parameter : int = DEFAULT_SWITCH_PARAMETER, rootkey : int = DEFAULT_ROOTKEY, configkey = DEFAULT_CONFIGKEY, cache: Cache = None, return_state = False, do_count_leaves=False, tokenizer=None, postgres_url=None):
        super().__init__()
        self.rootkey = rootkey
        self.configkey = configkey
        self.postgresql_connection = postgresql_connection
        self.postgres_url = postgres_url
        self.address_file = (
            os.environ.get("POSTGRES_ADDR_FILE")
            or os.environ.get("SHARED_POSTGRES")
        )
        self.reconnect_attempts = int(os.environ.get("POSTGRES_RECONNECT_ATTEMPTS", "30"))
        self.reconnect_delay = float(os.environ.get("POSTGRES_RECONNECT_DELAY", "2"))
        self.switch_parameter = switch_parameter
        self.table_name = table_name
        self.cache = cache
        self.base_select_query = sql.SQL('SELECT id, children, subtree, numleaves, childrenleaves FROM {} WHERE key = %s::integer[];')
        self.select_query = self.base_select_query.format(sql.Identifier(self.table_name))
        self.return_state = return_state
        self.do_count_leaves = do_count_leaves # slower if true

        self.tokenizer = tokenizer

        # Lightweight instrumentation.  These counters make it possible to
        # measure the database/cache split without adding timing to every
        # token by default.
        self.cache_hits = 0
        self.cache_misses = 0
        self.queries = 0
        self.query_time = 0.0
        self.merge_time = 0.0

        if self.postgresql_connection:
            self.get_config()

    def _current_postgres_url(self):
        if not self.address_file or not os.path.isfile(self.address_file) or not self.postgres_url:
            return self.postgres_url
        values = {}
        with open(self.address_file, encoding="utf-8") as address:
            for line in address:
                if "=" in line and not line.lstrip().startswith("#"):
                    key, value = line.strip().split("=", 1)
                    values[key] = value
        host = values.get("PG_IP") or values.get("PG_HOST")
        port = values.get("PG_PORT")
        if not host or not port:
            return self.postgres_url
        parsed = urlparse(self.postgres_url)
        userinfo = parsed.netloc.rsplit("@", 1)[0] if "@" in parsed.netloc else ""
        netloc = f"{userinfo}@{host}:{port}" if userinfo else f"{host}:{port}"
        return parsed._replace(netloc=netloc).geturl()

    def _reconnect(self):
        import psycopg

        last_error = None
        for attempt in range(1, self.reconnect_attempts + 1):
            try:
                if self.postgresql_connection is not None:
                    try:
                        self.postgresql_connection.close()
                    except Exception:
                        pass
                self.postgresql_connection = psycopg.connect(self._current_postgres_url())
                print(f"PostgreSQL reconnected on attempt {attempt}")
                return
            except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
                last_error = exc
                time.sleep(self.reconnect_delay)
        raise last_error

    def _query_postgresql(self, sequence):
        import psycopg

        for attempt in range(2):
            try:
                with self.postgresql_connection.cursor() as cursor:
                    cursor.execute(self.select_query, (sequence,))
                    return cursor.fetchall()
            except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
                if attempt:
                    raise
                print(f"PostgreSQL connection lost; reconnecting: {exc}")
                self._reconnect()

    def get_config(self):
        with self.postgresql_connection.cursor() as cursor:
            cursor.execute(self.select_query, ([self.configkey,],))
            query_result = cursor.fetchall()

            config = None
            for row, (query_id, children, subtree, numleaves, childrenleaves) in enumerate(query_result):
                if subtree:
                    config = pickle.loads(subtree)

            if config:
                print('Applying index config...')
                if 'switch_parameter' in config:
                    self.switch_parameter = config['switch_parameter']
                if 'rootkey' in config:
                    self.rootkey = config['rootkey']
                if 'tokenizer_name' in config:
                    self.tokenizer_name = config['tokenizer_name']

        return config

    def flush_cache(self):
        if self.cache is None:
            return
        flush = getattr(self.cache, 'flush', None)
        if callable(flush):
            flush()
        else:
            clear = getattr(self.cache, 'cache', None)
            if clear is not None and hasattr(clear, 'clear'):
                clear.clear()
        self.cache_hits = 0
        self.cache_misses = 0
        self.queries = 0
        self.query_time = 0.0
        self.merge_time = 0.0

    def _merge_next_tokens(self, src, dst):
        if src is not None:
            for key in src:
                if key in dst:
                    dst[key] += src[key]
                else:
                    dst[key] = src[key]

    def next_tokens(self, sequence, **kwargs):
        state = kwargs['state']

        sequence = [self.rootkey] + sequence

        _next_tokens = {}
        if len(sequence) <= self.switch_parameter:
            postgres_seq = sequence[:self.switch_parameter] # max length of sequences indexed in postgres

            _next_tokens = self._next_tokens_from_postgresql(postgres_seq, state = state)
        else:
            # continue in the subtree (added previously)
            try:
                _next_tokens, _ = state.subtree_cache.next_tokens(sequence)
            except EmptyIndexException:
                pass
            except TripleNotFoundException:
                pass

        if len(_next_tokens) == 0 and not kwargs.get('probe'):
            # a probe (e.g. "can the fact end here?") must not drop the subtree
            # the decoder is still reading
            state.end_of_triple_reset()

        extra = {
            'found_subtree': len(sequence) > self.switch_parameter,
            }
        if self.return_state:
            extra['state'] = state

        return _next_tokens, extra

    def _build_next_tokens_and_subtree(self, sequence, query_result):
        """Turn raw PostgreSQL rows into next tokens and a *canonical* subtree.

        The returned subtree is rooted at ``sequence`` and contains only the
        rows returned for this prefix.  Older code cached
        ``state.subtree_cache``, an accumulated tree that also held sibling
        branches explored earlier; every cache entry then duplicated a growing
        amount of overlapping trie data.  Canonical per-prefix subtrees are
        much smaller and make cache comparisons predictable.
        """
        _next_tokens = {}
        if len(query_result) == 0:
            return _next_tokens, None

        own_tree = DictIndex()
        totalnumleaves_subtree = 0
        for row, (query_id, children, subtree, numleaves, childrenleaves) in enumerate(query_result):
            for child, childleaves in zip(children, childrenleaves):
                if child not in _next_tokens:
                    _next_tokens[child] = 0
                _next_tokens[child] += childleaves

            if subtree:
                totalnumleaves_subtree += numleaves
                subtree = pickle.loads(subtree)
                current_tree = own_tree.to_dict(sequence, numleaves, subtree)
                if self.do_count_leaves and numleaves != own_tree.count_leaves(current_tree):
                    print('WARNING: number of leaves does not match after COUNT LEAVES for sequence {}.'.format(sequence))

                merge_numleaves = own_tree.merge(current_tree, update_numleaves=True)
                numleaves_diff = totalnumleaves_subtree - merge_numleaves
                if numleaves_diff != 0:
                    # WORKAROUND to solve duplicates (or wrong count) problem
                    print('WARNING: number of leaves does not match for sequence {}.'.format(sequence))

        canonical_subtree = own_tree if own_tree.tree[1] else None
        return _next_tokens, canonical_subtree

    def _apply_cached_subtree(self, state, subtree):
        """Give the decode state the subtree for this prefix when available."""
        if subtree is not None:
            state.subtree_cache = subtree

    def _next_tokens_from_postgresql(self, sequence, state):
        if self.cache is not None:
            _next_tokens, new_subtree_cache = self.cache.next_tokens(sequence)
            if _next_tokens is not None:
                self.cache_hits += 1
                self._apply_cached_subtree(state, new_subtree_cache)
                return _next_tokens
            self.cache_misses += 1

        start = time.perf_counter()
        query_result = self._query_postgresql(sequence)
        self.queries += 1
        self.query_time += time.perf_counter() - start

        start = time.perf_counter()
        _next_tokens, canonical_subtree = self._build_next_tokens_and_subtree(
            sequence, query_result)
        self.merge_time += time.perf_counter() - start

        self._apply_cached_subtree(state, canonical_subtree)

        if self.cache is not None:
            try:
                # SimpleCache serializes the subtree, so the state can keep the
                # original object without risking mutation of the cached copy.
                self.cache.add(sequence, _next_tokens, canonical_subtree)
            except Exception as e:
                print('WARNING: failed to populate cache', e)

        return _next_tokens

    def cache_stats(self):
        lookups = self.cache_hits + self.cache_misses
        stats = {
            'cache_enabled': self.cache is not None,
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'cache_hit_rate': (self.cache_hits / lookups) if lookups else 0.0,
            'queries': self.queries,
            'query_time_s': self.query_time,
            'merge_time_s': self.merge_time,
        }
        if self.cache is not None and hasattr(self.cache, 'stats'):
            stats['cache'] = self.cache.stats()
        return stats

class HTTPPostgresError(Exception):
    pass

def deserialize(data):
    return pickle.loads(data)

def serialize(obj):
    return pickle.dumps(obj)

class HTTPPostgresTrieIndex(PostgresTrieIndex):
    def __init__(self, base_url: str, rootkey : int = DEFAULT_ROOTKEY,configkey = DEFAULT_CONFIGKEY, switch_parameter : int = DEFAULT_SWITCH_PARAMETER, cache: Cache = None, return_state = False, do_count_leaves=False, rootcert=None, timeout=15, retry=5):
        super().__init__(postgresql_connection = None, table_name = 'dummy', cache = cache, configkey=configkey)
        self.base_url = base_url
        self.rootcert = rootcert
        self.timeout = timeout
        self.retry = retry

        self.session = requests.Session()

        retries = Retry(total=self.retry)

        self.session.mount(self.base_url, HTTPAdapter(max_retries=retries))

        self.get_config()

    def get_config(self):
        data = serialize(dict(sequence=[self.configkey,]))
        response = self.session.post(self.base_url,
            data=data,
            headers={'Content-Type': 'application/octet-stream'},
            verify=self.rootcert,
            timeout=self.timeout,
        )
        if not response.ok:
            raise HTTPPostgresError(response.text)
        query_result = deserialize(response.content)

        config = None
        for row, (query_id, children, subtree, numleaves, childrenleaves) in enumerate(query_result):
            if subtree:
                config = pickle.loads(subtree)

        if config:
            print('Applying index config...')
            if 'switch_parameter' in config:
                self.switch_parameter = config['switch_parameter']
            if 'rootkey' in config:
                self.rootkey = config['rootkey']
            if 'tokenizer_name' in config:
                self.tokenizer_name = config['tokenizer_name']

        return config

    def _next_tokens_from_postgresql(self, sequence, state):
        if self.cache is not None:
            _next_tokens, new_subtree_cache = self.cache.next_tokens(sequence)
            if _next_tokens is not None:
                self.cache_hits += 1
                self._apply_cached_subtree(state, new_subtree_cache)
                return _next_tokens
            self.cache_misses += 1

        data = serialize(dict(sequence=sequence))
        start = time.perf_counter()
        response = self.session.post(self.base_url,
            data=data,
            headers={'Content-Type': 'application/octet-stream'},
            verify=self.rootcert,
            timeout=self.timeout,
        )
        self.query_time += time.perf_counter() - start
        self.queries += 1
        if not response.ok:
            raise HTTPPostgresError(response.text)
        query_result = deserialize(response.content)

        start = time.perf_counter()
        _next_tokens, canonical_subtree = self._build_next_tokens_and_subtree(
            sequence, query_result)
        self.merge_time += time.perf_counter() - start

        self._apply_cached_subtree(state, canonical_subtree)

        if self.cache is not None:
            try:
                self.cache.add(sequence, _next_tokens, canonical_subtree)
            except Exception as e:
                print('WARNING: failed to populate cache', e)

        return _next_tokens

class PostgresIngestIndex(PostgresTrieIndex, DictIndex):
    '''
    Use only for ingest time
    '''
    def __init__(self, tokenizer_name, rootkey : int, switch_parameter : int, table_name, configkey : int):
        postgresql_connection = '' # inference
        PostgresTrieIndex.__init__(
            self,
            postgresql_connection=postgresql_connection,
            table_name=table_name,
            switch_parameter=switch_parameter,
            rootkey=rootkey,
            configkey=configkey,
        )
        DictIndex.__init__(self)

        self.create_table_query = sql.SQL('''CREATE TABLE IF NOT EXISTS {} (
            id BIGINT GENERATED ALWAYS AS IDENTITY,
            key INT[] NOT NULL,
            children INT[],
            numleaves INT,
            childrenleaves INT[],
            subtree BYTEA
        );''').format(sql.Identifier(self.table_name))
        self.create_pkey_query = sql.SQL('ALTER TABLE {} ADD PRIMARY KEY (id);').format(
            sql.Identifier(self.table_name))
        self.create_index_query = sql.SQL('CREATE INDEX {} ON {} USING BTREE (key);').format(
            sql.Identifier('idx_key_btree_' + self.table_name), sql.Identifier(self.table_name))
        self.drop_pkey_query = sql.SQL('ALTER TABLE {} DROP CONSTRAINT IF EXISTS {};').format(
            sql.Identifier(self.table_name), sql.Identifier(self.table_name + '_pkey'))
        self.drop_index_query = sql.SQL('DROP INDEX IF EXISTS {};').format(
            sql.Identifier('idx_key_btree_' + self.table_name))
        self.check_indexes_query = sql.SQL("SELECT count(*) FROM pg_indexes WHERE tablename = '{}';").format(
            sql.Identifier(self.table_name))

        self.truncate_query = sql.SQL("TRUNCATE TABLE {};").format(sql.Identifier(self.table_name))

        self.copy_query = sql.SQL('''COPY {} (key, children, numleaves, childrenleaves, subtree)
            FROM STDIN WITH (FREEZE)''').format(sql.Identifier(self.table_name))

        self.tokenizer_name = tokenizer_name

    def get_config_row(self):
        config = {
            'switch_parameter': self.switch_parameter,
            'rootkey': self.rootkey,
            'tokenizer_name': self.tokenizer_name,
        }
        return [self.configkey], None, None, None, pickle.dumps(config)

    def get_rows(self):
        # iterative depth first traversal with a stack
        # level[0] is numleaves
        key = [self.rootkey]
        stack = [(key, self.tree)]
        while len(stack) > 0:
            key, level = stack.pop()
            if len(level[1]) > 0: # otherwise nothing to do
                if isinstance(level[1][0], dict):
                    # branch here
                    children = list(level[1][0].keys())
                    childrenleaves = [level[1][0][child][0] for child in children]
                    next_levels = [level[1][0][child] for child in children]
                else: # is int -> only 1 child
                    children = [level[1][0]]
                    childrenleaves = [level[0]] # same numleaves as parent
                    next_levels = [[level[0], level[1][1:]]]

                if len(key) >= self.switch_parameter:
                    yield key, children, level[0], childrenleaves, pickle.dumps(level[1])
                else:
                    for child, next_level in zip(children, next_levels):
                        stack.append((key + [child], next_level))
                    if len(children) > 0:
                        # skip adding empty keys to save space
                        yield key, children, level[0], childrenleaves, None
            else:
                print('Found empty tree.')
