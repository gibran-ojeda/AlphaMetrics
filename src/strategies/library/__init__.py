"""Strategy catalogue: one module per strategy, auto-discovered by the registry.

Every public module here (name not starting with ``_``) is imported on the
first registry query; its ``@register`` decorator adds the strategy. Nothing
else has to be edited to add a strategy.
"""
