from configuronic.cli import CommandTree

from positronic.cli.eval.pages import episodes, open_page, report
from positronic.cli.eval.run import run
from positronic.cli.eval.share import create, list_shares, revoke
from positronic.cli.eval.submissions import cancel, catalog, download, list_submissions, set_station, status
from positronic.cli.eval.timing_report import timing_report

# Subcommands of `positronic eval`: `run` executes an eval, and the rest read back what it did.
commands: CommandTree = {
    'run': run,
    'status': status,
    'list': list_submissions,
    'cancel': cancel,
    'station': set_station,
    'catalog': catalog,
    'download': download,
    'report': report,
    'episodes': episodes,
    'open': open_page,
    'share': {'create': create, 'list': list_shares, 'revoke': revoke},
    'timing-report': timing_report,
}
