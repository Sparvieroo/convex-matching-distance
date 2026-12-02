# Hera

`hera-master.zip` is an unmodified snapshot of the master branch of Hera
(https://github.com/anigmetov/hera, last CHANGELOG entry 2.0.1), by
M. Kerber, D. Morozov and A. Nigmetov, used for the matching distance runs of
Section 7.1. It is included so that the runs can be reproduced with the same
version.

Hera is distributed under the GNU General Public License version 3, with some
components also under the BSD 3-Clause License; see `license.txt` inside the
archive. Compilation instructions are in the main `README.md`.

`hera_time_limit.patch` adds an optional time limit to `matching_dist`, used
in Section 7.3: when the environment variable `HERA_MD_TIME_LIMIT` is set to a
number of seconds, the computation stops after that time, returns its current
lower bound and writes "time limit reached, error not guaranteed" on stderr.
Without the variable Hera behaves as the original.
