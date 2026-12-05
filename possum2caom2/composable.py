# ***********************************************************************
# ******************  CANADIAN ASTRONOMY DATA CENTRE  *******************
# *************  CENTRE CANADIEN DE DONNÉES ASTRONOMIQUES  **************
#
#  (c) 2023.                            (c) 2023.
#  Government of Canada                 Gouvernement du Canada
#  National Research Council            Conseil national de recherches
#  Ottawa, Canada, K1A 0R6              Ottawa, Canada, K1A 0R6
#  All rights reserved                  Tous droits réservés
#
#  NRC disclaims any warranties,        Le CNRC dénie toute garantie
#  expressed, implied, or               énoncée, implicite ou légale,
#  statutory, of any kind with          de quelque nature que ce
#  respect to the software,             soit, concernant le logiciel,
#  including without limitation         y compris sans restriction
#  any warranty of merchantability      toute garantie de valeur
#  or fitness for a particular          marchande ou de pertinence
#  purpose. NRC shall not be            pour un usage particulier.
#  liable in any event for any          Le CNRC ne pourra en aucun cas
#  damages, whether direct or           être tenu responsable de tout
#  indirect, special or general,        dommage, direct ou indirect,
#  consequential or incidental,         particulier ou général,
#  arising from the use of the          accessoire ou fortuit, résultant
#  software.  Neither the name          de l'utilisation du logiciel. Ni
#  of the National Research             le nom du Conseil National de
#  Council of Canada nor the            Recherches du Canada ni les noms
#  names of its contributors may        de ses  participants ne peuvent
#  be used to endorse or promote        être utilisés pour approuver ou
#  products derived from this           promouvoir les produits dérivés
#  software without specific prior      de ce logiciel sans autorisation
#  written permission.                  préalable et particulière
#                                       par écrit.
#
#  This file is part of the             Ce fichier fait partie du projet
#  OpenCADC project.                    OpenCADC.
#
#  OpenCADC is free software:           OpenCADC est un logiciel libre ;
#  you can redistribute it and/or       vous pouvez le redistribuer ou le
#  modify it under the terms of         modifier suivant les termes de
#  the GNU Affero General Public        la “GNU Affero General Public
#  License as published by the          License” telle que publiée
#  Free Software Foundation,            par la Free Software Foundation
#  either version 3 of the              : soit la version 3 de cette
#  License, or (at your option)         licence, soit (à votre gré)
#  any later version.                   toute version ultérieure.
#
#  OpenCADC is distributed in the       OpenCADC est distribué
#  hope that it will be useful,         dans l’espoir qu’il vous
#  but WITHOUT ANY WARRANTY;            sera utile, mais SANS AUCUNE
#  without even the implied             GARANTIE : sans même la garantie
#  warranty of MERCHANTABILITY          implicite de COMMERCIALISABILITÉ
#  or FITNESS FOR A PARTICULAR          ni d’ADÉQUATION À UN OBJECTIF
#  PURPOSE.  See the GNU Affero         PARTICULIER. Consultez la Licence
#  General Public License for           Générale Publique GNU Affero
#  more details.                        pour plus de détails.
#
#  You should have received             Vous devriez avoir reçu une
#  a copy of the GNU Affero             copie de la Licence Générale
#  General Public License along         Publique GNU Affero avec
#  with OpenCADC.  If not, see          OpenCADC ; si ce n’est
#  <http://www.gnu.org/licenses/>.      pas le cas, consultez :
#                                       <http://www.gnu.org/licenses/>.
#
#  $Revision: 4 $
#
# ***********************************************************************
#

"""
Implements the default entry point functions for the workflow
application.

'run' executes based on either provided lists of work, or files on disk.
'run_incremental' executes incrementally, usually based on time-boxed intervals.
"""

import logging
import sys
import traceback

from shutil import move

from caom2pipe.data_source_composable import ListDirTimeBoxDataSource, TodoFileDataSource
from caom2pipe.manage_composable import Config
from caom2pipe.name_builder_composable import EntryBuilder
from caom2pipe.reader_composable import FileMetadataReader
from caom2pipe.run_composable import run_by_state, run_by_todo
from caom2pipe.transfer_composable import ScienceTransfer, VoScienceTransfer
from caom2pipe import plane_metadata_compute_augmentation
from possum2caom2 import fits2caom2_augmentation, preview_augmentation, storage_name
from possum2caom2.possum_execute import RCloneClients, RCloneEntryBuilder, RCloneTransfer, remote_execution
from vos import Client


META_VISITORS = [fits2caom2_augmentation, plane_metadata_compute_augementation]
DATA_VISITORS = [preview_augmentation]


class NoopScienceTransfer(ScienceTransfer):
    """NoFheadStoreVisit work-around with a renamed file - move the renamed file to the correct working directory."""

    def get(self, source, dest_fqn):
        move(source, dest_fqn)


def _run():
    """
    Uses a todo file to identify the work to be done.

    :return 0 if successful, -1 if there's any sort of failure. Return status
        is used by airflow for task instance management and reporting.
    """
    config = Config()
    config.get_executors()
    source_transfer = None
    vo_client = Client(vospace_certfile=config.proxy_fqn)
    clients = RCloneClients(config)
    clients.vo_client = vo_client
    if config.use_vos:
        source_transfer = VoScienceTransfer(vo_client)
    name_builder = EntryBuilder(storage_name.PossumName)
    return run_by_todo(
        config=config,
        name_builder=name_builder,
        meta_visitors=META_VISITORS,
        data_visitors=DATA_VISITORS,
        store_transfer=source_transfer,
        clients=clients,
    )


def run():
    """Wraps _run in exception handling, with sys.exit calls."""
    try:
        result = _run()
        sys.exit(result)
    except Exception as e:
        logging.error(e)
        tb = traceback.format_exc()
        logging.debug(tb)
        sys.exit(-1)


def _run_incremental():
    """Uses a state file with a timestamp to identify the work to be done."""
    config = Config()
    config.get_executors()
    data_source = ListDirTimeBoxDataSource(config)
    name_builder = EntryBuilder(storage_name.PossumName)
    clients = RCloneClients(config)
    return run_by_state(
        config=config,
        sources=[data_source],
        meta_visitors=META_VISITORS,
        data_visitors=DATA_VISITORS,
        name_builder=name_builder,
        clients=clients,
    )


def run_incremental():
    """Wraps _run_incremental in exception handling."""
    try:
        _run_incremental()
        sys.exit(0)
    except Exception as e:
        logging.error(e)
        tb = traceback.format_exc()
        logging.debug(tb)
        sys.exit(-1)


def _run_remote():
    """Uses a state file with a timestamp to identify work to be done at Pawsey s3 system."""
    return remote_execution()


def run_remote():
    """Wraps _run_remote in exception handling."""
    try:
        _run_remote()
        sys.exit(0)
    except Exception as e:
        logging.error(e)
        tb = traceback.format_exc()
        logging.debug(tb)
        sys.exit(-1)


def _run_remote_todo():
    """Uses a todo file to identify work to be done at Pawsey s3 system. The entries in the todo file must include
    Pawsey path information."""
    #   use a TodoRunner with a RemoteTodoDataSource that is responsible for the copy and rename.
    logging.debug('Begin remote_execution')
    config = Config()
    config.get_executors()
    clients = RCloneClients(config)
    local_metadata_reader = FileMetadataReader()
    source_transfer = NoopScienceTransfer()
    name_builder = RCloneEntryBuilder(storage_name.PossumName, config, local_metadata_reader)
    data_sources = []
    for data_source in config.data_sources:
        data_source = TodoFileDataSource(config)
        data_sources.append(data_source)

    result = run_by_todo(
        config=config,
        name_builder=name_builder,
        sources=data_sources,
        meta_visitors=META_VISITORS,
        data_visitors=DATA_VISITORS,
        store_transfer=source_transfer,
        clients=clients,
        metadata_reader=local_metadata_reader,
    )
    return result


def run_remote_todo():
    """Wraps _run_remote_todo in exception handling."""
    try:
        _run_remote_todo()
        sys.exit(0)
    except Exception as e:
        logging.error(e)
        tb = traceback.format_exc()
        logging.debug(tb)
        sys.exit(-1)
