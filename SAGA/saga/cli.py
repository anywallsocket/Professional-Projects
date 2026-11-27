def add_objective_arguments(parser):
    """Shared opt-in selection flags; None preserves a recipe/report setting."""
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--boltzmann', dest='objective_mode', action='store_const',
                      const='boltzmann', default=None,
                      help='Boltzmann-weight probe energies within each arrangement')
    mode.add_argument('--objective-mode', choices=['mean', 'boltzmann', 'probe_window'], default=None,
                      help='Override the recipe/report objective (default: mean for new configs)')
    parser.add_argument('--site-kT', '--site-kt', dest='site_kT', type=float,
                        help='Boltzmann energy scale in eV (default: 0.05)')
