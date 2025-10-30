import importlib
from django.core.management.base import BaseCommand
from django.core.management import call_command
from django.conf import settings
import logging

LOG = logging.getLogger(__name__)


def _load_callable(path: str):
    module_name, func_name = path.rsplit('.', 1)
    module = importlib.import_module(module_name)
    return getattr(module, func_name)


class Command(BaseCommand):
    help = "Run migrations with optional pre/post hooks defined in settings.ENHANCED_MIGRATE_HOOKS"

    def handle(self, *args, **options):
        hooks = getattr(settings, 'ENHANCED_MIGRATE_HOOKS', {}) or {}
        pre = hooks.get('pre', [])
        post = hooks.get('post', [])

        for p in pre:
            try:
                LOG.info('Running pre-migrate hook: %s', p)
                fn = _load_callable(p)
                fn()
            except Exception as e:
                LOG.exception('Pre-migrate hook failed: %s', e)

        call_command('migrate')

        for p in post:
            try:
                LOG.info('Running post-migrate hook: %s', p)
                fn = _load_callable(p)
                fn()
            except Exception as e:
                LOG.exception('Post-migrate hook failed: %s', e)
